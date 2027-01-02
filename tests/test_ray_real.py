"""Tests against a REAL Ray install (skipped cleanly when ray is missing)."""
import time
from pathlib import Path

import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.backends.local import run_local
from tests import strategies as S

ray = pytest.importorskip("ray")
from honestsweep.backends import ray as rb

pytestmark = pytest.mark.ray


@pytest.fixture
def ray_up():
    """Shared 2-CPU local Ray, kept across tests (re-created if a test shut it down)."""
    if not ray.is_initialized():
        ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)


@pytest.fixture
def ray_down():
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture(scope="module", autouse=True)
def _final_shutdown():
    yield
    if ray.is_initialized():
        ray.shutdown()


@pytest.fixture
def data(make_data):
    return make_data(300)


def _tasks(grid):
    return list(enumerate(grid))


def sleepy(data, a, d, mark_dir):
    """Strategy for cancellation tests: leaves a start marker, sleeps, leaves an end marker."""
    (Path(mark_dir) / f"start{a}").touch()
    time.sleep(d)
    (Path(mark_dir) / f"end{a}").touch()
    return data["ret"]


def sleepy_first_fast(data, a, mark_dir):
    return sleepy(data, a, 0.0 if a == 0 else 6.0, mark_dir)


def test_matches_local_exactly(ray_up, data):
    tasks = _tasks([{"lookback": lb, "hold": h} for lb in (5, 10, 20) for h in (1, 5)])
    loc = {o.idx: (o.returns, o.error) for o in run_local(S.momentum, data, tasks, n_jobs=1)}
    got = {o.idx: (o.returns, o.error) for o in rb.run_ray(S.momentum, data, tasks)}
    assert loc.keys() == got.keys()
    for i, (series, err) in loc.items():
        assert err is None and got[i][1] is None
        pd.testing.assert_series_equal(series, got[i][0])
    assert ray.is_initialized()  # caller's Ray is left running


def test_failed_trials_captured(ray_up, data):
    out = {o.idx: (o.returns, o.error) for o in rb.run_ray(S.flaky, data, _tasks([{"a": 1}, {"a": 3}, {"a": 2}]))}
    assert out[0][1] is None and out[2][1] is None
    assert out[1][0] is None and "RuntimeError: boom" in out[1][1]


def test_study_run_matches_local(ray_up, tmp_path, data):
    grid = {"lookback": [5, 10], "hold": [1, 5]}
    res = {}
    for backend in ("local", "ray"):
        s = hs.Study(backend, data=data, root=tmp_path / backend)
        s.strategy(S.momentum)
        s.run(grid, backend=backend, n_jobs=2, progress=False)
        res[backend] = s.trials().sort_values("grid_pos").reset_index(drop=True)
    cols = ["status", "n_obs", "sharpe", "mean", "std", "skew", "kurtosis", "cache_key"]
    pd.testing.assert_frame_equal(res["local"][cols], res["ray"][cols])


def test_closure_strategy_pickled_by_value(ray_up, data):
    scale = 7

    def make():
        offset = 0.5

        def strat(d, a):
            return d["ret"] * scale + offset * a
        return strat

    fn = make()
    got = {o.idx: o.returns for o in rb.run_ray(fn, data, _tasks([{"a": 1}, {"a": 2}]))}
    assert all(r is not None for r in got.values())
    pd.testing.assert_series_equal(got[1], fn(data, 2).astype(float))


def test_module_level_strategy_in_test_module(ray_up, data):
    got = [o.returns for o in rb.run_ray(_local_strategy, data, _tasks([{"a": 1}]))]
    assert got[0] is not None


def _local_strategy(data, a):
    return data["ret"] + a


def test_data_and_function_put_once(ray_up, data, monkeypatch):
    calls = []
    real_put = ray.put
    monkeypatch.setattr(ray, "put", lambda v, *a, **k: calls.append(1) or real_put(v, *a, **k))
    res = list(rb.run_ray(S.flaky, data, _tasks([{"a": i} for i in (1, 2, 4, 5, 6)])))
    assert len(res) == 5 and len(calls) == 2  # data + fn, not one per task


def test_empty_tasks_does_not_start_ray(ray_down, data):
    assert not ray.is_initialized()
    assert list(rb.run_ray(S.flaky, data, [])) == []
    assert not ray.is_initialized()


def test_n_jobs_cap(ray_up, data, tmp_path):
    """With n_jobs=1 on a 2-CPU Ray, trials must never overlap."""
    tasks = _tasks([{"a": i, "d": 0.4, "mark_dir": str(tmp_path)} for i in range(3)])
    t0 = time.perf_counter()
    res = list(rb.run_ray(sleepy, data, tasks, n_jobs=1))
    assert sorted(o.idx for o in res) == [0, 1, 2] and all(o.error is None for o in res)
    assert time.perf_counter() - t0 >= 3 * 0.4  # serial: cannot be faster than the sum


def test_early_close_cancels_tasks(ray_up, data, tmp_path):
    fast = {"a": 0, "d": 0.0, "mark_dir": str(tmp_path)}
    slow = [{"a": i, "d": 6.0, "mark_dir": str(tmp_path)} for i in (1, 2, 3, 4)]
    gen = rb.run_ray(sleepy, data, _tasks([fast, *slow]), n_jobs=2)
    first = next(gen)
    assert first[0] == 0
    gen.close()  # what a KeyboardInterrupt in the consumer's loop ends up doing
    time.sleep(8)  # long enough for un-cancelled 6s tasks to finish
    ends = sorted(p.name for p in tmp_path.glob("end*"))
    assert ends == ["end0"], ends
    # and the cluster is free again: a new trial runs immediately
    out = list(rb.run_ray(S.flaky, data, _tasks([{"a": 1}])))
    assert out[0][2] is None


def test_started_here_is_shut_down(ray_down, data):
    assert not ray.is_initialized()
    out = list(rb.run_ray(S.flaky, data, _tasks([{"a": 1}])))
    assert out[0][2] is None
    assert not ray.is_initialized()


def test_explicit_cluster_address(ray_down, data):
    """Driver connects to an already-running head by address and leaves it running."""
    from ray.cluster_utils import Cluster
    cluster = Cluster(initialize_head=True, head_node_args={"num_cpus": 2, "include_dashboard": False})
    try:
        out = list(rb.run_ray(S.flaky, data, _tasks([{"a": 1}, {"a": 3}]), address=cluster.address))
        assert sorted(o[0] for o in out) == [0, 1]
        assert not ray.is_initialized()  # driver disconnected
        ray.init(address=cluster.address)  # head still alive
        assert ray.cluster_resources()["CPU"] >= 2
        ray.shutdown()
    finally:
        if ray.is_initialized():
            ray.shutdown()
        cluster.shutdown()


def test_study_interrupt_cancels_ray_tasks(ray_up, data, tmp_path, monkeypatch):
    """KeyboardInterrupt while recording a result must stop the backend deterministically,
    even while the traceback (and so the run() frame) is still alive, as in a notebook."""
    marks = tmp_path / "marks"
    marks.mkdir()
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(sleepy_first_fast)
    orig = s.ledger.add
    calls = []

    def add(row, *a, **kw):
        calls.append(1)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return orig(row, *a, **kw)

    monkeypatch.setattr(s.ledger, "add", add)
    grid = {"a": [0, 1, 2, 3, 4], "mark_dir": [str(marks)]}
    with pytest.raises(KeyboardInterrupt) as excinfo:  # keeps run()'s frame alive
        s.run(grid, backend="ray", n_jobs=2, progress=False)
    time.sleep(6)
    ends = sorted(p.name for p in marks.glob("end*"))
    assert ends == ["end0"], f"tasks were not cancelled: {ends}"
    del excinfo


def test_unset_n_jobs_runs_everything_in_a_cluster_sized_window(ray_up, data):
    """n_jobs None and -1 use max(8, 4 x CPUs) in flight; every task still completes."""
    assert rb.cluster_window(ray) == max(8, 4 * int(ray.cluster_resources()["CPU"]))
    tasks = _tasks([{"a": i} for i in range(30)])
    for n_jobs in (None, -1):
        out = list(rb.run_ray(S.flaky, data, tasks, n_jobs=n_jobs))
        assert sorted(o.idx for o in out) == list(range(30))
