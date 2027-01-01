"""The Backend protocol: registry, capabilities, outcome kinds, and agreement between backends."""
import pandas as pd
import pytest

from honestsweep.backends import LocalBackend, SerialBackend, TrialOutcome, get_backend
from honestsweep.backends.base import Backend, check_timeout, outcome_from_result
from honestsweep.errors import UsageError
from tests import strategies as S


@pytest.fixture
def data(make_data):
    return make_data(200)


def _tasks(grid):
    return list(enumerate(grid))


def test_get_backend_registry():
    assert isinstance(get_backend("local"), LocalBackend)
    assert get_backend("ray", ray_address="auto").address == "auto"  # does not import ray
    with pytest.raises(UsageError, match="unknown backend 'dask': choose 'local' or 'ray'"):
        get_backend("dask")
    for b in (get_backend("local"), get_backend("ray"), SerialBackend()):
        backend: Backend = b  # structural: mypy checks the protocol
        assert isinstance(backend.name, str)


def test_capabilities_and_max_in_flight():
    assert get_backend("local").capabilities.supports_timeout
    assert not get_backend("ray").capabilities.supports_timeout
    assert not SerialBackend().capabilities.needs_pickling
    assert LocalBackend().max_in_flight(3, 10) == 3 and LocalBackend().max_in_flight(8, 2) == 2
    assert SerialBackend().max_in_flight(8, 2) == 1
    ray = get_backend("ray")
    assert ray.max_in_flight(None, 5) == 5 and ray.max_in_flight(-1, 5) == 5 and ray.max_in_flight(2, 5) == 2


def test_outcome_kinds_serial(data):
    out = list(SerialBackend().run(S.flaky, data, _tasks([{"a": 1}, {"a": 3}])))
    assert [o.kind for o in out] == ["ok", "strategy"]
    assert isinstance(out[0].returns, pd.Series) and out[0].error is None
    assert out[1].returns is None and "RuntimeError: boom" in out[1].error
    assert all(isinstance(o, TrialOutcome) and o.duration >= 0 for o in out)


def test_serial_and_pool_agree(data):
    tasks = _tasks([{"lookback": lb, "hold": 5} for lb in (5, 10, 20)] + [{"lookback": 5, "hold": "x"}])
    one = {o.idx: o for o in LocalBackend().run(S.momentum, data, tasks, n_jobs=1)}
    two = {o.idx: o for o in LocalBackend().run(S.momentum, data, tasks, n_jobs=2)}
    assert one.keys() == two.keys() == {0, 1, 2, 3}
    for i, o in one.items():
        assert o.kind == two[i].kind
        if o.returns is not None:
            pd.testing.assert_series_equal(o.returns, two[i].returns)


def test_timeout_outcome_kind(data):
    out = list(LocalBackend().run(S.hang_on_3, data, _tasks([{"a": 1}, {"a": 3}]), n_jobs=1, timeout=1.5))
    assert {o.idx: o.kind for o in out} == {0: "ok", 1: "timeout"}
    assert out[1].error == "timeout after 1.5s"


def test_closing_the_generator_stops_serial_work(data):
    calls = []

    def fn(d, a):
        calls.append(a)
        return d["ret"]

    gen = SerialBackend().run(fn, data, _tasks([{"a": i} for i in range(5)]))
    assert next(gen).idx == 0
    gen.close()
    assert calls == [0]


def test_bad_arguments_raise_usage_errors(data):
    with pytest.raises(UsageError, match="n_jobs must be"):
        list(LocalBackend().run(S.flaky, data, _tasks([{"a": 1}]), n_jobs=0))
    for bad in (0, -1, True, "5", float("inf")):
        with pytest.raises(UsageError, match="timeout must be"):
            check_timeout(bad)
    check_timeout(None)
    check_timeout(0.5)


def test_outcome_from_result():
    s = pd.Series([1.0])
    assert outcome_from_result(3, s, None, 1.0).kind == "ok"
    o = outcome_from_result(3, None, "E: x", 1.0)
    assert o.kind == "strategy" and o.idx == 3 and o[0] == 3
