import os
import sqlite3
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from tests import qa_fixtures as Q

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)]), "LOKY_MAX_CPU_COUNT": "2"}


def run_py(code, tmp_path, env=None, timeout=120, name="script.py"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(code))
    return subprocess.run([sys.executable, str(p)], capture_output=True, text=True, timeout=timeout,
                          env={**ENV, **(env or {})}, cwd=str(tmp_path))


@pytest.fixture
def data():
    return Q.make_data(300)


def mk(tmp_path, data, fn, name="t"):
    s = hs.Study(name, data=data, root=tmp_path / name)
    s.strategy(fn)
    return s


def run(s, grid, **kw):
    kw.setdefault("n_jobs", 1)
    kw.setdefault("progress", False)
    return s.run(grid, **kw)


# ------------------------------------------------------------ ledger / rerun / retry
def test_rerun_no_new_trials(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2, 3]})
    run(s, {"a": [1, 2, 3]})
    run(s, {"a": [3, 2, 1]})
    assert len(s.trials()) == 3


def test_overlapping_grid_adds_only_new(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2, 3]})
    r = run(s, {"a": [2, 3, 4, 5]})
    assert len(s.trials()) == 5
    assert r.honest().n_trials_raw == 5


def test_failed_retry_n_not_overcounted(tmp_path, data):
    s = mk(tmp_path, data, Q.fails_on_3)
    run(s, {"a": [1, 2, 3, 4]})
    r = run(s, {"a": [1, 2, 3, 4]})
    h = r.honest()
    assert h.n_trials_raw == 4
    assert h.n_trials_ok == 3
    assert len(r.trials) == 4  # deduped view


def test_failed_retry_adds_ledger_rows_debatable(tmp_path, data):
    s = mk(tmp_path, data, Q.fails_on_3)
    for _ in range(3):
        run(s, {"a": [1, 2, 3, 4]})
    t = s.trials()
    assert (t.status == "failed").sum() == 3  # one failed row per retry (documented in report)
    assert (t.status == "ok").sum() == 3


def test_failed_then_fixed_code_counts_both_versions(tmp_path, data):
    s = mk(tmp_path, data, Q.fails_on_3)
    run(s, {"a": [3]})
    s.strategy(Q.good)
    r = run(s, {"a": [3]})
    assert r.honest().n_trials_raw == 2


def test_force_rerun_keeps_n_and_one_row_per_key(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2]})
    r = run(s, {"a": [1, 2]}, force=True)
    assert len(s.trials()) == 4  # history rows are kept
    assert len(r.ok()) == 2  # but reads see one row per cache_key
    assert r.honest().n_trials_raw == 2


def test_force_on_uncached_adds(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1]}, force=True)
    assert len(s.trials()) == 1


def test_reset(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2]})
    with pytest.raises(ValueError):
        s.reset()
    assert len(s.trials()) == 2
    s.reset(confirm=True)
    assert len(s.trials()) == 0
    assert list((s.root / "returns").glob("*.parquet")) == []
    r = run(s, {"a": [1, 2]})
    assert r.honest().n_trials_raw == 2
    ev = sqlite3.connect(s.ledger.db_path).execute("select message from events").fetchall()
    assert any("reset" in m[0] for m in ev)


def test_reopen_same_process_and_study_open(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2]})
    s2 = hs.Study.open("t", data=data, root=tmp_path / "t")
    s2.strategy(Q.good)
    run(s2, {"a": [1, 2]})
    assert len(s2.trials()) == 2


def test_open_missing_study(tmp_path):
    with pytest.raises(FileNotFoundError):
        hs.Study.open("nope", root=tmp_path / "nope")
    assert not (tmp_path / "nope").exists()


def test_open_missing_study_does_not_create_dir_in_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path / "home"))
    with pytest.raises(FileNotFoundError):
        hs.Study.open("ghost")
    assert not (tmp_path / "home" / "ghost").exists()


def test_reopen_in_new_process(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2, 3]})
    s.ledger.close()
    code = f"""
    import honestsweep as hs
    from tests import qa_fixtures as Q
    d = Q.make_data(300)
    s = hs.Study.open("t", data=d, root={str(tmp_path / 't')!r})
    s.strategy(Q.good)
    r = s.run({{"a": [1, 2, 3]}}, n_jobs=1, progress=False)
    assert len(s.trials()) == 3, len(s.trials())
    print(r.honest().n_trials_raw)
    """
    p = run_py(code, tmp_path)
    assert p.returncode == 0, p.stderr
    assert p.stdout.strip().endswith("3")


def test_run_without_strategy_or_data(tmp_path, data):
    s = hs.Study("x", data=data, root=tmp_path / "x")
    with pytest.raises(RuntimeError, match="strategy"):
        s.run({"a": [1]}, progress=False)
    s = hs.Study("y", root=tmp_path / "y")
    s.strategy(Q.good)
    with pytest.raises(RuntimeError, match="data"):
        s.run({"a": [1]}, progress=False)


def test_backend_unknown(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    with pytest.raises(ValueError, match="unknown backend"):
        s.run({"a": [1]}, backend="nope", progress=False)


def test_decorator_form_and_depends_on(tmp_path, data):
    s = hs.Study("d", data=data, root=tmp_path / "d")
    s.strategy(depends_on=[Q.helper])(Q.uses_helper)
    s1 = s._code_hash
    s.strategy(depends_on=[Q.helper_changed])(Q.uses_helper)
    assert s._code_hash != s1


# ------------------------------------------------------------ data change
def test_different_data_hash_results_and_n(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1, 2, 3, 4]})
    d2 = data.copy()
    d2.iloc[0, 0] += 0.01
    s2 = hs.Study("t", data=d2, root=tmp_path / "t")
    s2.strategy(Q.good)
    r2 = run(s2, {"a": [1, 2]})
    assert len(s2.trials()) == 6  # recomputed, not served from old data's cache
    assert len(r2.trials) == 2 and len(r2.ok()) == 2
    h = r2.honest()
    assert h.n_trials_ok == 2
    # N counts distinct (code, params) across data versions: a=1..4 -> 4
    assert h.n_trials_raw == 4
    # back to the first data: cache still hits
    s3 = hs.Study("t", data=data, root=tmp_path / "t")
    s3.strategy(Q.good)
    r3 = run(s3, {"a": [1, 2, 3, 4]})
    assert len(s3.trials()) == 6 and len(r3.ok()) == 4


def test_stale_data_hash_after_mutation_debatable(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"a": [1]})
    s.data.iloc[0, 0] += 1.0  # mutate in place after construction
    run(s, {"a": [1]})
    assert len(s.trials()) == 1  # hash computed once in __init__: served from stale cache


def test_two_study_objects_same_folder(tmp_path, data):
    a = mk(tmp_path, data, Q.good, "t")
    b = hs.Study("t", data=data, root=tmp_path / "t")
    b.strategy(Q.good)
    run(a, {"a": [1, 2]})
    r = run(b, {"a": [1, 2, 3]})
    assert len(a.trials()) == 3
    assert r.honest().n_trials_raw == 3
    assert len(a.trials()) == len(b.trials())


def test_results_honest_is_cached_but_refreshes(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    r = run(s, {"a": [1, 2, 3]})
    h1 = r.honest()
    run(s, {"a": [4, 5]})
    assert r.honest().n_trials_raw == 5 and h1.n_trials_raw == 3
    assert r.honest() is r.honest()  # cached while the ledger is unchanged
    assert len(r.ok()) == 5


# ------------------------------------------------------------ strategy outputs
def only(s):
    t = s.trials()
    assert len(t) == 1
    return t.iloc[0]


@pytest.mark.parametrize("fn,msg", [(Q.ret_nan, "NaN"), (Q.ret_inf, "inf"), (Q.ret_empty, "empty"),
                                    (Q.ret_const, "volatility"), (Q.ret_df, "1-dim"),
                                    (Q.ret_str, "could not convert"), (Q.ret_none, "NaN"),
                                    (Q.always_fails, "ValueError")])
def test_bad_strategy_outputs_fail_not_crash(tmp_path, data, fn, msg):
    s = mk(tmp_path, data, fn)
    r = run(s, {"a": [1]})
    row = only(s)
    assert row.status == "failed" and msg in row.error
    with pytest.raises(ValueError, match="no successful"):
        r.best()
    with pytest.raises(ValueError, match="no successful"):
        r.honest()
    out = r.report(str(tmp_path / "r.html"))  # a page is written even though honest() raises
    assert "No trial succeeded" in Path(out).read_text(encoding="utf-8")
    assert len(r.trials) == 1 and r.ok().empty


@pytest.mark.parametrize("fn", [Q.ret_list, Q.ret_np])
def test_list_and_ndarray_outputs_ok(tmp_path, data, fn):
    s = mk(tmp_path, data, fn)
    r = run(s, {"a": [1, 2, 3]})
    assert len(r.ok()) == 3
    r.honest()


def test_ndarray_output_loses_index_and_report_still_works(tmp_path, data):
    s = mk(tmp_path, data, Q.ret_np)
    r = run(s, {"a": [1, 2, 3]})
    r.report(str(tmp_path / "r.html"))


def test_strategy_raises_isolated_n_jobs_2(tmp_path, data):
    s = mk(tmp_path, data, Q.fails_on_3)
    r = run(s, {"a": [1, 2, 3, 4]}, n_jobs=2)
    assert len(r.ok()) == 3 and (s.trials().status == "failed").sum() == 1


def test_diff_index_per_config(tmp_path, data):
    s = mk(tmp_path, data, Q.diff_index)
    r = run(s, {"a": [1, 5, 20, 50]})
    h = r.honest()
    assert h.n_trials_raw == 4
    r.report(str(tmp_path / "r.html"))


def test_disjoint_indexes_honest_and_report_do_not_crash(tmp_path, data):
    s = mk(tmp_path, data, Q.disjoint_index)
    r = run(s, {"a": [0, 1, 2]})
    assert r.returns_matrix().empty or len(r.returns_matrix()) == 0
    r.honest()
    r.report(str(tmp_path / "r.html"))


@pytest.mark.parametrize("T", [1, 2, 3, 5, 9])
def test_tiny_data(tmp_path, T):
    d = Q.make_data(T)
    s = mk(tmp_path, d, Q.good)
    r = run(s, {"a": [0.1, 0.2, 0.3]})
    if T == 1:
        assert (s.trials().status == "failed").all()
        with pytest.raises(ValueError, match="no successful"):
            r.honest()
    else:
        h = r.honest()
        assert h.n_trials_raw == 3
        r.report(str(tmp_path / f"r{T}.html"))


def test_single_config_grid(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    r = run(s, {"a": [1]})
    h = r.honest()
    assert h.n_trials_raw == 1 and h.pbo is None and h.n_trials_effective is None
    assert "few trials" in " ".join(h.flags)
    r.report(str(tmp_path / "r.html"))


def test_empty_grid_variants(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    r = run(s, {"a": []})
    assert r.trials.empty
    with pytest.raises(ValueError, match="no successful"):
        r.honest()
    r = run(s, [])
    assert r.trials.empty


def test_empty_dict_grid_runs_once_and_fails_with_clear_error(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {})
    row = only(s)
    assert row.status == "failed" and "TypeError" in row.error


def test_wrong_param_name_is_failed_trial_not_crash(tmp_path, data):
    s = mk(tmp_path, data, Q.good)
    run(s, {"zzz": [1, 2]})
    assert (s.trials().status == "failed").all()


def test_nan_in_data_and_progress_true(tmp_path, data):
    d = data.copy()
    d.iloc[10, 0] = np.nan
    s = mk(tmp_path, d, Q.good)
    r = s.run({"a": [1, 2]}, n_jobs=1, progress=True)
    assert (s.trials().status == "failed").all() and "NaN" in s.trials().error[0]
    del r


def test_series_data(tmp_path):
    d = Q.make_data(200)["ret"]

    def strat(data, a):
        return data * (1 + a) + a * 1e-4

    s = hs.Study("ser", data=d, root=tmp_path / "ser")
    s.strategy(strat)
    r = run(s, {"a": [1, 2, 3]})
    assert len(r.ok()) == 3
    r.report(str(tmp_path / "r.html"))


def test_ndarray_data_has_no_index(tmp_path):
    d = np.random.default_rng(0).normal(0, 0.01, 200)

    def strat(data, a):
        return pd.Series(data * (1 + a) + a * 1e-4)

    s = hs.Study("arr", data=d, root=tmp_path / "arr")
    s.strategy(strat)
    r = run(s, {"a": [1, 2, 3]})
    assert r.ppy == 252
    r.honest()


# ------------------------------------------------------------ backend
def test_njobs_equivalence(tmp_path, data):
    out = {}
    for nj in (1, 2, -1):
        s = mk(tmp_path, data, Q.good, f"n{nj}")
        r = run(s, {"a": [1, 2, 3, 4, 5, 6]}, n_jobs=nj)
        t = r.trials.sort_values("params")  # ledger order under n_jobs>1 is completion order
        out[nj] = (t["params"].tolist(), t["sharpe"].round(12).tolist(), t["code_hash"].tolist())
        h = r.honest()
        out[nj] += (round(h.dsr_raw_n, 10), h.n_trials_raw)
    assert out[1] == out[2] == out[-1]


def test_closure_capturing_variables(tmp_path, data):
    k = 5
    offset = pd.Series(1e-4, index=data.index)

    def strat(d, a):
        return d["ret"] * (1 + a / k) + offset

    s = hs.Study("cl", data=data, root=tmp_path / "cl")
    s.strategy(strat)
    r = run(s, {"a": [1, 2, 3]}, n_jobs=2)
    assert len(r.ok()) == 3


def test_closure_value_changes_hash(tmp_path, data):
    def make(k):
        def strat(d, a):
            return d["ret"] * (1 + a / k) + 1e-4
        return strat

    s = mk(tmp_path, data, make(5))
    h1 = s._code_hash
    s.strategy(make(7))
    assert s._code_hash != h1  # captured variable changes are logic changes


def test_unpicklable_exception_in_worker(tmp_path, data):
    s = mk(tmp_path, data, Q.raises_unpicklable)
    r = run(s, {"a": [1, 2, 3]}, n_jobs=2)
    t = s.trials()
    assert (t.status == "failed").all() and len(t) == 3
    assert "unpicklable" in t.error[0]
    del r


def test_strategy_in_main_script_njobs2(tmp_path):
    code = f"""
    import honestsweep as hs, numpy as np, pandas as pd
    def helper(x):
        return x * 2
    def strat(data, a):
        return helper(data["ret"]) * a * 0.5 + 1e-4 * a
    if __name__ == "__main__":
        rng = np.random.default_rng(0)
        d = pd.DataFrame({{"ret": rng.normal(0, .01, 300)}}, index=pd.bdate_range("2020", periods=300))
        s = hs.Study("m", data=d, root={str(tmp_path / 'm')!r})
        s.strategy(strat)
        r = s.run({{"a": [1, 2, 3, 4]}}, n_jobs=2, progress=False)
        print("OK", len(r.ok()), s.trials().status.tolist())
    """
    p = run_py(code, tmp_path)
    assert p.returncode == 0, p.stderr[-1500:]
    assert "OK 4" in p.stdout


# ------------------------------------------------------------ concurrency / crash
WRITER = """
import sys, time
import honestsweep as hs
from tests import qa_fixtures as Q
if __name__ == "__main__":
    wid, root = int(sys.argv[1]), sys.argv[2]
    d = Q.make_data(300)
    s = hs.Study("c", data=d, root=root)
    s.strategy(Q.good)
    lo = wid * 5
    r = s.run({"a": list(range(lo, lo + 10))}, n_jobs=1, progress=False)
    print("done", len(r.ok()))
"""


def _spawn_writers(tmp_path, root, n=4):
    (tmp_path / "w.py").write_text(WRITER)
    procs = [subprocess.Popen([sys.executable, str(tmp_path / "w.py"), str(i), str(root)], env=ENV,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmp_path))
             for i in range(n)]
    return procs, [p.communicate(timeout=150) for p in procs]


def test_concurrent_fresh_root_start(tmp_path):
    procs, outs = _spawn_writers(tmp_path, tmp_path / "fresh")
    for p, (o, e) in zip(procs, outs):
        assert p.returncode == 0, e[-300:]


def test_concurrent_processes_same_ledger(tmp_path):
    root = tmp_path / "c"
    hs.Study("c", root=root).ledger.close()  # create schema/WAL once to avoid the fresh-root race
    procs, outs = _spawn_writers(tmp_path, root)
    for p, (o, e) in zip(procs, outs):
        assert p.returncode == 0, e[-1500:]
    con = sqlite3.connect(root / "ledger.sqlite")
    assert con.execute("pragma integrity_check").fetchone()[0] == "ok"
    rows = pd.read_sql_query("select * from trials", con)
    assert set(rows.params) == {f'{{"a": {i}}}' for i in range(25)} - set()
    assert (rows.status == "ok").all()
    # every ok row has a readable parquet
    for k in rows.cache_key.unique():
        s = pd.read_parquet(root / "returns" / f"{k}.parquet")["returns"]
        assert len(s) > 100
    d = Q.make_data(300)
    s = hs.Study("c", data=d, root=root)
    s.strategy(Q.good)
    r = s.run({"a": list(range(25))}, n_jobs=1, progress=False)
    assert r.honest().n_trials_raw == 25
    assert len(r.trials) == 25


def test_concurrent_duplicate_rows_are_deduped_in_results(tmp_path):
    (tmp_path / "w.py").write_text(WRITER)
    root = tmp_path / "c"
    hs.Study("c", root=root).ledger.close()
    procs = [subprocess.Popen([sys.executable, str(tmp_path / "w.py"), "0", str(root)], env=ENV,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=str(tmp_path))
             for _ in range(3)]  # identical grids -> races on the same cache_keys
    for p in procs:
        _o, e = p.communicate(timeout=150)
        assert p.returncode == 0, e[-1500:]
    s = hs.Study("c", data=Q.make_data(300), root=root)
    s.strategy(Q.good)
    r = s.run({"a": list(range(10))}, n_jobs=1, progress=False)
    assert r.honest().n_trials_raw == 10 and len(r.trials) == 10
    assert len(pd.read_parquet(root / "returns" / f"{r.trials.cache_key[0]}.parquet")) > 100


SLOW = """
import sys, time
import honestsweep as hs
from tests import qa_fixtures as Q
def slow(data, a):
    time.sleep(0.4)
    return data["ret"] * (1 + a) + a * 1e-4
if __name__ == "__main__":
    s = hs.Study("k", data=Q.make_data(300), root=sys.argv[1])
    s.strategy(slow)
    s.run({"a": list(range(40))}, n_jobs=1, progress=False)
"""


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="hard-kill of a child holding an open SQLite handle is flaky on Windows (file locks)",
)
def test_kill_mid_sweep_then_resume(tmp_path):
    (tmp_path / "slow.py").write_text(SLOW)
    root = tmp_path / "k"
    p = subprocess.Popen([sys.executable, str(tmp_path / "slow.py"), str(root)], env=ENV,
                         cwd=str(tmp_path), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    deadline = time.time() + 60
    n = 0
    while time.time() < deadline:
        time.sleep(0.5)
        try:
            n = sqlite3.connect(root / "ledger.sqlite", timeout=5).execute(
                "select count(*) from trials").fetchone()[0]
        except sqlite3.Error:
            n = 0
        if n >= 4:
            break
    p.kill()
    p.wait()
    assert 4 <= n < 40
    con = sqlite3.connect(root / "ledger.sqlite")
    assert con.execute("pragma integrity_check").fetchone()[0] == "ok"
    before = con.execute("select count(*) from trials").fetchone()[0]
    con.close()

    # resume in-process with a fast version of the same logic hash -> must reuse cache
    code = SLOW.replace("time.sleep(0.4)", "pass")
    (tmp_path / "fast.py").write_text(code)
    r = subprocess.run([sys.executable, str(tmp_path / "fast.py"), str(root)], env=ENV, cwd=str(tmp_path),
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    s = hs.Study("k", data=Q.make_data(300), root=root)
    t = s.trials()
    # the sleep line was removed -> new code hash (documented behaviour), so compare per code hash
    first = t[t.code_hash == t.code_hash.iloc[0]]
    assert len(first) == before
    assert first.params.is_unique
    for k in first.cache_key:
        assert (root / "returns" / f"{k}.parquet").exists()
