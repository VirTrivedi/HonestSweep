"""0.5.0 C5: opt-in ``share_data`` (shared memory for pool workers)."""
import multiprocessing as mp
import os
import subprocess
import sys
import textwrap
import time
from multiprocessing import shared_memory

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.backends import shared as sh
from honestsweep.backends.local import run_local
from honestsweep.errors import UsageError, WorkerPoolError
from honestsweep.identity.data import data_id

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def _frame(n=400, tz=None):
    r = np.random.default_rng(3)
    idx = pd.date_range("2020-01-01", periods=n, freq="D", tz=tz)
    df = pd.DataFrame({"ret": r.normal(0, 0.01, n), "vol": r.random(n),
                       "flag": r.random(n) > 0.5, "n": np.arange(n)}, index=idx)
    df["ts"] = idx.tz_localize(None) if tz else idx
    return df


def _gone(name):
    try:
        shared_memory.SharedMemory(name=name)
    except FileNotFoundError:
        return True
    return False


@pytest.fixture
def segments(monkeypatch):
    """Names of every segment the parent creates during the test (and a check that they are all gone)."""
    names = []
    real = shared_memory.SharedMemory

    class Rec(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            if k.get("create"):
                names.append(self.name)

    monkeypatch.setattr(sh.shared_memory, "SharedMemory", Rec)
    yield names
    for n in names:
        assert _gone(n), f"segment {n} leaked"


@pytest.fixture(params=["spawn", "fork", "forkserver"])
def start_method(request):
    if request.param not in mp.get_all_start_methods():
        pytest.skip(f"{request.param} not available")
    prev = mp.get_start_method(allow_none=True)
    mp.set_start_method(request.param, force=True)
    yield request.param
    mp.set_start_method(prev, force=True)


# module-level strategies: importable in spawned workers
def strat(data, a):
    return data["ret"] * (1 + a / 100)


def mutating(data, a):
    data.iloc[0, 0] = 5.0
    return data["ret"] * (1 + a / 100)


def reassigning(data, a):
    data["ret"] = data["ret"] * 2  # allowed: replaces the column, does not write the shared buffer
    return data["ret"] * (1 + a / 100)


def readonly_probe(data, a):
    try:
        data.iloc[0, 0] = 1.0
        ro = 0.0
    except ValueError:
        ro = 1.0
    return pd.Series([ro, 0.01 + a / 1000, 0.02, 0.0, -0.01])


def dies(data, a):
    os._exit(3)


def raises_kbd(data, a):
    raise KeyboardInterrupt


def slow(data, a):
    if a == 1:
        time.sleep(3600)
    return data["ret"] * (1 + a / 100)


# ---------------------------------------------------------------- unit: SharedData

@pytest.mark.parametrize("tz", [None, "UTC", "America/New_York"])
def test_roundtrip_identical_to_original(segments, tz):
    df = _frame(tz=tz)
    s = sh.SharedData(df)
    shm = sh._attach(s.spec.name)
    try:
        out = sh.rebuild(s.spec, shm)
        assert data_id(out) == data_id(df)
        assert out.equals(df) and out.index.equals(df.index)
        assert out.index.dtype == df.index.dtype and out.index.freq == df.index.freq
        assert list(out.columns) == list(df.columns) and out.dtypes.equals(df.dtypes)
        with pytest.raises(ValueError, match="read-only"):
            out.iloc[0, 0] = 1.0
        out["ret"] = out["ret"] * 2  # replacing a column works
        del out
    finally:
        gc_and_close(shm)
    s.close()
    s.close()  # idempotent


def gc_and_close(shm):
    import gc
    gc.collect()
    try:
        shm.close()
    except BufferError:
        pass


def test_series_and_column_order(segments):
    ser = _frame()["vol"].rename("v")
    s = sh.SharedData(ser)
    shm = sh._attach(s.spec.name)
    out = sh.rebuild(s.spec, shm)
    assert out.equals(ser) and out.name == "v" and out.dtype == ser.dtype
    del out
    gc_and_close(shm)
    s.close()


def test_multiindex_and_int_labels(segments):
    df = pd.DataFrame(np.arange(12.0).reshape(6, 2), index=pd.MultiIndex.from_product([[1, 2, 3], ["a", "b"]]))
    s = sh.SharedData(df)
    shm = sh._attach(s.spec.name)
    out = sh.rebuild(s.spec, shm)
    assert out.equals(df) and out.index.equals(df.index)
    del out
    gc_and_close(shm)
    s.close()


@pytest.mark.parametrize("data,why", [
    (pd.DataFrame({"a": [1.0], "s": ["x"]}), "dtype"),
    (pd.DataFrame({"a": pd.array([1, 2], dtype="Int64")}), "Int64"),
    (pd.DataFrame({"a": pd.Categorical(["x", "y"])}), "category"),
    ({"a": pd.DataFrame({"x": [1.0]})}, "dict"),
    (np.arange(3.0), "ndarray"),
])
def test_unshareable_reasons(data, why):
    with pytest.raises(sh.Unshareable) as e:
        sh.SharedData(data)
    assert why in str(e.value) or "not a DataFrame" in str(e.value)


def test_segment_unlinked_on_close(segments):
    s = sh.SharedData(_frame())
    name = s.spec.name
    assert not _gone(name)
    s.close()
    assert _gone(name)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX resource tracker")
def test_parent_killed_tracker_unlinks(tmp_path):
    script = textwrap.dedent("""
        import sys, time, numpy as np, pandas as pd
        from honestsweep.backends.shared import SharedData
        s = SharedData(pd.DataFrame({"a": np.arange(1000.0)}))
        print(s.spec.name, flush=True)
        time.sleep(600)
    """)
    p = subprocess.Popen([sys.executable, "-c", script], stdout=subprocess.PIPE, text=True)
    name = p.stdout.readline().strip()
    assert name and not _gone(name)
    p.kill()
    p.wait()
    p.stdout.close()
    for _ in range(100):  # the resource tracker notices the closed pipe and unlinks
        if _gone(name):
            break
        time.sleep(0.1)
    else:
        pytest.fail("segment survived a killed parent")


def test_no_resource_warnings_or_tracker_noise(tmp_path):
    script = textwrap.dedent("""
        import numpy as np, pandas as pd, honestsweep as hs
        def f(data, a):
            return data["ret"] * (1 + a / 100)
        if __name__ == "__main__":
            d = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, .01, 300)},
                             index=pd.date_range("2020", periods=300))
            s = hs.Study("t", data=d, root=r"%s" + "/study"); s.strategy(f)
            s.run({"a": list(range(6))}, n_jobs=2, share_data=True)
            s.ledger.close()
    """) % tmp_path
    path = tmp_path / "run_share.py"
    path.write_text(script)
    r = subprocess.run([sys.executable, "-W", "error::ResourceWarning", str(path)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "leaked" not in r.stderr and "resource_tracker" not in r.stderr, r.stderr


# ---------------------------------------------------------------- Study.run

def _signature(study, res):
    t = study.trials().sort_values("cache_key")
    cols = ["cache_key", "params", "code_hash", "data_hash", "status", "n_obs", "sharpe", "mean", "std",
            "skew", "kurtosis", "returns_sha256"]
    return t[cols].reset_index(drop=True), res.honest().to_dict()


@pytest.mark.parametrize("n_jobs", [2, 4])
def test_identical_results_on_and_off(tmp_path, segments, start_method, n_jobs):
    df = _frame(600, tz="UTC")
    out = {}
    for on in (False, True):
        s = hs.Study("t", data=df, root=tmp_path / str(on))
        s.strategy(strat)
        res = s.run({"a": list(range(12))}, n_jobs=n_jobs, share_data=on)
        out[on] = _signature(s, res)
        assert s.data_hash == data_id(df)
    pd.testing.assert_frame_equal(out[False][0], out[True][0])
    assert out[False][1] == out[True][1]
    assert len(segments) == 1  # only the share_data=True run created one


def test_workers_get_read_only_data(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(readonly_probe)
    s.run({"a": [1, 2, 3]}, n_jobs=2, share_data=True)
    t = s.trials()
    assert (t.status == "ok").all()
    m = s.results().returns_matrix()
    assert (m.iloc[0] == 1.0).all()  # first value is 1.0 only if the in-place write raised ValueError


def test_mutating_strategy_fails_with_clear_hint(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(mutating)
    s.run({"a": [1, 2]}, n_jobs=2, share_data=True)
    t = s.trials()
    assert (t.status != "ok").all()
    assert "read-only" in t.error.iloc[0] and "data.copy()" in t.error.iloc[0]


def test_mutating_strategy_fine_without_share(tmp_path):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(mutating)
    s.run({"a": [1, 2]}, n_jobs=2)
    assert (s.trials().status == "ok").all()


def test_column_reassignment_allowed(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(reassigning)
    s.run({"a": [1, 2]}, n_jobs=2, share_data=True)
    assert (s.trials().status == "ok").all()


def test_string_column_falls_back_with_info_diagnostic(tmp_path, segments):
    df = _frame()
    df["name"] = "x"
    on = hs.Study("on", data=df, root=tmp_path / "on")
    on.strategy(strat)
    res_on = on.run({"a": [1, 2, 3]}, n_jobs=2, share_data=True)
    off = hs.Study("off", data=df, root=tmp_path / "off")
    off.strategy(strat)
    res_off = off.run({"a": [1, 2, 3]}, n_jobs=2)
    d = [x for x in on.run_diagnostics if x.code == "run.share_data_fallback"]
    assert len(d) == 1 and d[0].severity == "info" and "dtype" in d[0].message
    assert not [x for x in off.run_diagnostics if x.code == "run.share_data_fallback"]
    assert res_on.honest().to_dict() == res_off.honest().to_dict()
    assert segments == []


def test_share_data_is_noop_when_serial(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(strat)
    s.run({"a": [1, 2, 3]}, n_jobs=1, share_data=True)
    assert (s.trials().status == "ok").all() and segments == [] and not s.run_diagnostics


def test_share_data_with_auto(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(strat)
    s.run({"a": list(range(10))}, n_jobs="auto", share_data=True)
    assert (s.trials().status == "ok").all()


def test_share_data_with_timeout(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(slow)
    s.run({"a": [0, 1, 2]}, n_jobs=2, timeout=8, share_data=True)
    t = s.trials().set_index("cache_key")
    assert sorted(t.failure_kind.fillna("ok")) == ["ok", "ok", "timeout"]
    assert len(segments) == 1  # respawned workers attach to the same segment


def test_ray_rejects_share_data(tmp_path):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(strat)
    with pytest.raises(UsageError, match="share_data"):
        s.run({"a": [1]}, backend="ray", share_data=True)


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_share_data_must_be_bool(tmp_path, bad):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(strat)
    with pytest.raises(UsageError, match="share_data"):
        s.run({"a": [1]}, n_jobs=2, share_data=bad)


# ---------------------------------------------------------------- lifecycle

def test_worker_crash_cleans_up(tmp_path, segments):
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(dies)
    with pytest.raises(WorkerPoolError):
        s.run({"a": [1, 2, 3, 4]}, n_jobs=2, share_data=True)
    assert len(segments) == 1


def test_exception_in_consumer_cleans_up(segments):
    gen = run_local(strat, _frame(), [(i, {"a": i}) for i in range(20)], n_jobs=2, share_data=True)
    next(gen)
    with pytest.raises(KeyboardInterrupt):
        try:
            raise KeyboardInterrupt
        finally:
            gen.close()
    assert len(segments) == 1


def test_generator_closed_early_timeout_path(segments):
    gen = run_local(strat, _frame(), [(i, {"a": i}) for i in range(6)], n_jobs=2, timeout=30, share_data=True)
    next(gen)
    gen.close()
    assert len(segments) == 1


def test_unstarted_generator_creates_nothing(segments):
    run_local(strat, _frame(), [(0, {"a": 1}), (1, {"a": 2})], n_jobs=2, share_data=True)
    assert segments == []


def test_attach_does_not_register_with_tracker(monkeypatch):
    """Workers must not register the parent's segment (the Python <= 3.12 tracker bug)."""
    if sys.platform == "win32" or sys.version_info >= (3, 13):
        pytest.skip("no tracker / track=False path")
    from multiprocessing import resource_tracker
    calls = []
    real = resource_tracker.register
    monkeypatch.setattr(resource_tracker, "register", lambda *a, **k: (calls.append(a), real(*a, **k)))
    s = sh.SharedData(pd.DataFrame({"a": np.arange(10.0)}))
    assert len(calls) == 1  # the creation
    shm = sh._attach(s.spec.name)
    assert len(calls) == 1
    shm.close()
    s.close()


# ---------------------------------------------------------------- review round: mutations, orphans, memory

def _doubled(d):
    return d.assign(ret=d["ret"] * 2)


def test_mismatching_rebuild_falls_back_and_unlinks(monkeypatch, segments):
    """If the frame rebuilt from the segment differs, nothing is shared (guards the verification)."""
    real = sh.rebuild
    monkeypatch.setattr(sh, "rebuild", lambda spec, shm: _doubled(real(spec, shm)))
    with pytest.raises(sh.Unshareable, match="does not match"):
        sh.SharedData(_frame())
    assert len(segments) == 1  # created, then released by the failure path


def test_dtype_mismatch_alone_is_caught(monkeypatch, segments):
    real = sh.rebuild
    monkeypatch.setattr(sh, "data_id", lambda d: "same")
    monkeypatch.setattr(sh, "rebuild", lambda spec, shm: real(spec, shm).astype("float32"))
    with pytest.raises(sh.Unshareable, match="does not match"):
        sh.SharedData(pd.DataFrame({"a": np.arange(5.0)}))


def test_study_falls_back_with_diagnostic_on_mismatch(tmp_path, monkeypatch, segments):
    real = sh.rebuild
    monkeypatch.setattr(sh, "rebuild", lambda spec, shm: _doubled(real(spec, shm)))
    s = hs.Study("t", data=_frame(), root=tmp_path)
    s.strategy(strat)
    s.run({"a": [1, 2, 3]}, n_jobs=2, share_data=True)
    assert (s.trials().status == "ok").all()
    assert [d.code for d in s.run_diagnostics if d.code == "run.share_data_fallback"]
    assert "does not match" in s.run_diagnostics[-1].message


def test_finalizer_unlinks_a_dropped_handle(segments):
    """Without close(): garbage collection (and atexit) must still unlink the segment."""
    import gc
    s = sh.SharedData(_frame())
    name = s.spec.name
    assert not _gone(name)
    del s
    gc.collect()
    assert _gone(name)


def test_workers_get_views_backed_by_the_segment(segments):
    """Deterministic memory proxy: the data a worker holds is the segment itself, not a copy."""
    from honestsweep.backends import pool
    df = _frame()
    s = sh.SharedData(df)
    try:
        pool._STATE.clear()
        pool._init(__import__("cloudpickle").dumps(strat), None, s.spec)
        data, shm = pool._STATE["data"], pool._STATE["shm"]
        seg = np.frombuffer(shm.buf, dtype="u1")
        for col in ("ret", "vol"):
            arr = data[col].to_numpy()
            assert np.shares_memory(arr, seg) and not arr.flags.writeable
        del data, arr, seg
        pool._STATE.clear()
        import gc
        gc.collect()
    finally:
        s.close()


def _maxrss_probe(data, a):
    import resource
    mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 << 20 if sys.platform == "darwin" else 1 << 10)
    return pd.Series([mb / 1e4, 0.001, -0.001, 0.002])  # the first value is the worker's peak RSS in MB / 1e4


@pytest.mark.skipif(sys.platform == "win32", reason="needs the resource module")
def test_worker_peak_memory_does_not_scale_with_data(tmp_path, segments):
    n = 1_500_000
    df = pd.DataFrame(np.random.default_rng(0).normal(size=(n, 10)))  # 120 MB
    df.columns = [str(c) for c in df.columns]
    peaks = {}
    for on in (False, True):
        s = hs.Study("t", data=df, root=tmp_path / str(on))
        s.strategy(_maxrss_probe)
        s.run({"a": [1, 2, 3, 4]}, n_jobs=2, share_data=on)
        peaks[on] = float(s.results().returns_matrix().iloc[0].max()) * 1e4
    data_mb = df.memory_usage().sum() / 1e6
    # pickling costs a worker at least one full copy; sharing must save most of that
    assert peaks[False] - peaks[True] > 0.6 * data_mb, (peaks, data_mb)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX resource tracker")
def test_killed_parent_with_pool_workers_is_cleaned_up(tmp_path):
    script = textwrap.dedent("""
        import sys, time, numpy as np, pandas as pd, honestsweep as hs
        from honestsweep.backends import shared as sh
        real = sh.SharedData.__init__
        def init(self, data):
            real(self, data)
            print(self.spec.name, flush=True)
        sh.SharedData.__init__ = init
        def slow(data, a):
            time.sleep(600)
            return data["ret"]
        if __name__ == "__main__":
            d = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, .01, 300)},
                             index=pd.date_range("2020", periods=300))
            s = hs.Study("t", data=d, root=sys.argv[1]); s.strategy(slow)
            s.run({"a": list(range(8))}, n_jobs=2, share_data=True)
    """)
    path = tmp_path / "killed_parent.py"
    path.write_text(script)
    p = subprocess.Popen([sys.executable, str(path), str(tmp_path / "st")], stdout=subprocess.PIPE, text=True)
    try:
        name = p.stdout.readline().strip()
        assert name
        time.sleep(3)  # let the workers attach and start a trial
        assert not _gone(name)
        p.kill()
        p.wait()
        for _ in range(300):  # workers notice the dead parent within ~1 s; the tracker then unlinks
            if _gone(name):
                break
            time.sleep(0.1)
        else:
            pytest.fail("segment survived a killed parent with orphaned workers")
    finally:
        p.stdout.close()
