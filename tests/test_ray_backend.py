import importlib.util
import sys
import types

import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.backends.local import run_local
from tests import strategies as S

HAVE_RAY = importlib.util.find_spec("ray") is not None


class _Ref:
    def __init__(self, value):
        self.value = value


def make_fake_ray():
    """Minimal in-process stand-in for ray: put/remote/wait/get/cancel/init/shutdown."""
    ray = types.ModuleType("ray")
    ray.calls = {"put": 0, "init": [], "shutdown": 0}
    ray._up = False

    def init(address=None, **kw):
        ray.calls["init"].append(address)
        ray._up = True

    def shutdown():
        ray.calls["shutdown"] += 1
        ray._up = False

    def put(v):
        ray.calls["put"] += 1
        return _Ref(v)

    class _Remote:
        def __init__(self, f):
            self.f = f

        def remote(self, *args):
            args = [a.value if isinstance(a, _Ref) else a for a in args]
            try:
                return _Ref(("ok", self.f(*args)))
            except Exception as e:  # noqa: BLE001
                return _Ref(("err", e))

    def remote(*a, **kw):
        return lambda f: _Remote(f)

    def wait(refs, num_returns=1):
        return refs[-num_returns:], refs[:-num_returns]  # reverse order: out-of-order finish

    def get(ref):
        kind, v = ref.value
        if kind == "err":
            raise v
        return v

    ray.init, ray.shutdown, ray.put, ray.remote = init, shutdown, put, remote
    ray.wait, ray.get, ray.cancel = wait, get, lambda ref: None
    ray.is_initialized = lambda: ray._up
    return ray


@pytest.fixture
def fake_ray(monkeypatch):
    ray = make_fake_ray()
    monkeypatch.setitem(sys.modules, "ray", ray)
    return ray


@pytest.fixture
def data(make_data):
    return make_data(300)


def _tasks(grid):
    return list(enumerate(grid))


def test_same_results_as_local(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    tasks = _tasks([{"lookback": lb, "hold": 5} for lb in (5, 10, 20)])
    loc = {o.idx: o.returns for o in run_local(S.momentum, data, tasks, n_jobs=1)}
    got = {o.idx: o.returns for o in run_ray(S.momentum, data, tasks)}
    assert loc.keys() == got.keys()
    for i, series in loc.items():
        pd.testing.assert_series_equal(series, got[i])
    assert fake_ray.calls["put"] == 2  # data and the strategy function, each put once for all tasks
    assert fake_ray.calls["shutdown"] == 1


def test_failures_captured_and_validated(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    out = {o.idx: (o.returns, o.error) for o in run_ray(S.flaky, data, _tasks([{"a": 1}, {"a": 3}]))}
    assert out[0][1] is None and out[1][0] is None
    assert "RuntimeError: boom" in out[1][1]


def test_worker_crash_becomes_failed_trial(fake_ray, data, monkeypatch):
    from honestsweep.backends import ray as rb
    monkeypatch.setattr(rb, "_task", lambda *a: (_ for _ in ()).throw(OSError("worker died")))
    res = list(rb.run_ray(S.flaky, data, _tasks([{"a": 1}])))
    assert res[0].idx == 0 and res[0].returns is None and "worker died" in res[0].error
    assert res[0].kind == "infra"  # a lost worker, not a strategy error


def test_address_passed_and_existing_cluster_kept(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    list(run_ray(S.flaky, data, _tasks([{"a": 1}]), address="ray://head:10001"))
    assert fake_ray.calls["init"] == ["ray://head:10001"]
    fake_ray._up = True  # already initialised by the caller
    list(run_ray(S.flaky, data, _tasks([{"a": 1}])))
    assert len(fake_ray.calls["init"]) == 1 and fake_ray._up


def test_empty_tasks_and_n_jobs_cap(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    assert list(run_ray(S.flaky, data, [])) == []
    res = list(run_ray(S.flaky, data, _tasks([{"a": i} for i in (1, 2, 4, 5)]), n_jobs=2))
    assert sorted(o.idx for o in res) == [0, 1, 2, 3]


def test_missing_ray_message(monkeypatch, data):
    from honestsweep.backends.ray import run_ray
    monkeypatch.setitem(sys.modules, "ray", None)  # makes `import ray` raise ImportError
    with pytest.raises(ImportError, match=r"pip install honestsweep\[ray\]"):
        list(run_ray(S.flaky, data, _tasks([{"a": 1}])))


def test_unknown_backend(tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(S.flaky)
    with pytest.raises(ValueError, match="unknown backend 'dask'"):
        s.run({"a": [1]}, backend="dask", progress=False)


def test_study_run_ray_fake(fake_ray, tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(S.flaky)
    s.run({"a": [1, 2, 3]}, backend="ray", ray_address="auto", progress=False)
    t = s.trials()
    assert sorted(t.status) == ["failed", "ok", "ok"]
    assert fake_ray.calls["init"] == ["auto"]


@pytest.mark.skipif(not HAVE_RAY, reason="ray not installed")
def test_real_ray_matches_local(tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(S.flaky)
    s.run({"a": [1, 2, 3]}, backend="ray", n_jobs=2, progress=False)
    t = s.trials()
    assert sorted(t.status) == ["failed", "ok", "ok"]


def test_function_is_put_once_and_shared_by_every_task(fake_ray, data, monkeypatch):
    from honestsweep.backends import ray as rb
    seen = []
    monkeypatch.setattr(rb, "_task", lambda fn, d, idx, params: seen.append(fn) or rb.outcome_from_result(
        idx, pd.Series([0.0, 0.01, -0.01]), None, 0.0))
    res = list(rb.run_ray(S.flaky, data, _tasks([{"a": i} for i in range(6)]), n_jobs=2))
    assert sorted(o.idx for o in res) == list(range(6))
    assert fake_ray.calls["put"] == 2  # data + fn, independent of the number of tasks
    assert seen == [S.flaky] * 6


# -- the in-flight window: n_jobs None/-1 = max(8, 4 x cluster CPUs), a positive n_jobs is a hard cap ----
class _Cluster:
    """Wraps the fake ray: a settable CPU count, and a record of how many refs were in flight."""

    def __init__(self, ray, cpus):
        self.cpus, self.reads, self.inflight, self.cancelled, self.completed = cpus, 0, [], 0, 0
        self.fail = False
        real_wait = ray.wait

        def cluster_resources():
            self.reads += 1
            if self.fail:
                raise RuntimeError("no cluster view")
            return {"CPU": self.cpus} if self.cpus is not None else {}

        def wait(refs, num_returns=1):
            self.inflight.append(len(refs))
            self.completed += 1
            return real_wait(refs, num_returns)

        def cancel(ref):
            self.cancelled += 1

        ray.cluster_resources, ray.wait, ray.cancel = cluster_resources, wait, cancel


def _quick(_data, a):
    return pd.Series([0.0, 0.01, -0.01])


@pytest.mark.parametrize("n_jobs", [None, -1])
@pytest.mark.parametrize("cpus, window", [(1, 8), (2, 8), (4, 16), (16, 64), (None, 8)])
def test_unset_n_jobs_uses_a_cluster_sized_window(fake_ray, data, n_jobs, cpus, window):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, cpus)
    res = list(run_ray(_quick, data, _tasks([{"a": i} for i in range(100)]), n_jobs=n_jobs))
    assert sorted(o.idx for o in res) == list(range(100))  # every task ran, refilled as others finished
    assert max(cl.inflight) == window  # reached, never exceeded
    assert cl.reads == 1


def test_positive_n_jobs_is_a_hard_cap_even_on_a_big_cluster(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, 100)
    res = list(run_ray(_quick, data, _tasks([{"a": i} for i in range(40)]), n_jobs=3))
    assert len(res) == 40 and max(cl.inflight) == 3
    assert cl.reads == 0  # a fixed cap never asks the cluster


def test_n_jobs_above_the_cluster_cpu_count_is_allowed(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, 2)  # window would be 8
    list(run_ray(_quick, data, _tasks([{"a": i} for i in range(60)]), n_jobs=30))
    assert max(cl.inflight) == 30


def test_fewer_tasks_than_the_window(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, 8)
    assert len(list(run_ray(_quick, data, _tasks([{"a": i} for i in range(5)])))) == 5
    assert max(cl.inflight) == 5


def test_cluster_resources_failing_falls_back_to_8(fake_ray, data):
    from honestsweep.backends.ray import cluster_window, run_ray
    cl = _Cluster(fake_ray, 64)
    cl.fail = True
    assert cluster_window(fake_ray) == 8
    assert len(list(run_ray(_quick, data, _tasks([{"a": i} for i in range(30)])))) == 30
    assert max(cl.inflight) == 8


def test_window_is_reread_every_200_completions(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, 2)  # window 8
    gen = run_ray(_quick, data, _tasks([{"a": i} for i in range(450)]))
    n = 0
    for _ in gen:
        n += 1
        if n == 150:
            cl.cpus = 10  # the cluster autoscales; the next read is at 200 completions
    assert n == 450
    assert cl.reads == 3  # at the start, and after 200 and 400 completions
    assert max(cl.inflight[:199]) == 8
    assert max(cl.inflight) == 40  # 4 x 10 once the window was re-read


def test_window_can_shrink_on_reread(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, 10)  # window 40
    n = 0
    for _ in run_ray(_quick, data, _tasks([{"a": i} for i in range(450)])):
        n += 1
        if n == 100:
            cl.cpus = 1
    assert max(cl.inflight[:150]) == 40 and max(cl.inflight[-100:]) == 8


def test_closing_the_generator_cancels_at_most_a_window(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    cl = _Cluster(fake_ray, 1)  # window 8
    gen = run_ray(_quick, data, _tasks([{"a": i} for i in range(100)]))
    next(gen)
    gen.close()
    assert 0 < cl.cancelled <= 8
    assert fake_ray.calls["shutdown"] == 1
