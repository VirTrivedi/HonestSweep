import importlib.util
import sys
import types

import numpy as np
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
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=300)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 300)}, index=idx)


def _tasks(grid):
    return list(enumerate(grid))


def test_same_results_as_local(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    tasks = _tasks([{"lookback": lb, "hold": 5} for lb in (5, 10, 20)])
    loc = {i: r for i, r, e, d in run_local(S.momentum, data, tasks, n_jobs=1)}
    got = {i: r for i, r, e, d in run_ray(S.momentum, data, tasks)}
    assert loc.keys() == got.keys()
    for i, series in loc.items():
        pd.testing.assert_series_equal(series, got[i])
    assert fake_ray.calls["put"] == 1  # data shipped once
    assert fake_ray.calls["shutdown"] == 1


def test_failures_captured_and_validated(fake_ray, data):
    from honestsweep.backends.ray import run_ray
    out = {i: (r, e) for i, r, e, d in run_ray(S.flaky, data, _tasks([{"a": 1}, {"a": 3}]))}
    assert out[0][1] is None and out[1][0] is None
    assert "RuntimeError: boom" in out[1][1]


def test_worker_crash_becomes_failed_trial(fake_ray, data, monkeypatch):
    from honestsweep.backends import ray as rb
    monkeypatch.setattr(rb, "_task", lambda *a: (_ for _ in ()).throw(OSError("worker died")))
    res = list(rb.run_ray(S.flaky, data, _tasks([{"a": 1}])))
    assert res[0][0] == 0 and res[0][1] is None and "worker died" in res[0][2]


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
    assert sorted(r[0] for r in res) == [0, 1, 2, 3]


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
