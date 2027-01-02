"""0.5.0 C1: the run.pool_overhead info diagnostic and the opt-in n_jobs="auto"."""
import json
import time

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import diagnostics as dg
from honestsweep.backends import local as local_mod
from honestsweep.backends import njobs
from honestsweep.backends.local import LocalBackend
from honestsweep.backends.njobs import auto_uses_pool, pool_was_slower, resolve_n_jobs
from honestsweep.backends.serial import run_serial
from honestsweep.errors import UsageError

GRID = {"a": list(range(30))}


def _data(n=120):
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, n)}, index=idx)


def _study(tmp_path, sleep=0.0):
    s = hs.Study("s", data=_data(), root=tmp_path / "s")

    def strat(data, a):
        if sleep:
            time.sleep(sleep)
        return data["ret"] * (1 + a / 100)

    s.strategy(strat)
    return s


def _codes(study):
    return [d.code for d in study.run_diagnostics]


@pytest.fixture
def slow_pool(monkeypatch):
    """A 'pool' that is the serial loop plus a fixed start-up cost, so timing does not depend on the machine."""
    def fake(fn, data, tasks, n_jobs):
        time.sleep(0.3)
        yield from run_serial(fn, data, tasks)
    monkeypatch.setattr(local_mod, "run_pool", fake)


# -- the decision rules (pure) --------------------------------------------------------------
def test_pool_was_slower_rule():
    assert pool_was_slower([1e-4] * 100, parent_s=0.1, wall_s=1.0)
    assert not pool_was_slower([1e-4] * 100, parent_s=0.1, wall_s=0.05)        # pool won
    assert not pool_was_slower([0.02] * 100, parent_s=0.1, wall_s=5.0)         # not cheap: never flagged
    assert not pool_was_slower([], 0.0, 1.0)
    edge = njobs.POOL_MEDIAN_MAX_S
    assert pool_was_slower([edge * 0.99] * 10, 0.0, 10.0) and not pool_was_slower([edge] * 10, 0.0, 10.0)


def test_auto_uses_pool_rule():
    start = njobs.POOL_START_S * njobs.AUTO_MARGIN
    assert not auto_uses_pool([1e-4] * 3, 200, cpus=8)
    assert auto_uses_pool([0.05] * 3, 200, cpus=8)
    n = 100
    just_over, just_under = start / n * 1.01, start / n * 0.99
    assert auto_uses_pool([just_over] * 3, n, cpus=8) and not auto_uses_pool([just_under] * 3, n, cpus=8)
    assert not auto_uses_pool([0.05] * 3, 200, cpus=1)      # nothing to gain on one CPU
    assert not auto_uses_pool([0.05] * 3, 1, cpus=8)
    assert auto_uses_pool([0.001, 0.001, 9.0], n, cpus=8) is False  # the median, not the mean


# -- the diagnostic, end to end -----------------------------------------------------------------
def test_diagnostic_fires_for_a_cheap_strategy_on_a_pool(tmp_path, slow_pool):
    s = _study(tmp_path)
    s.run(GRID, n_jobs=4, progress=False)
    (d,) = s.run_diagnostics
    assert d.code == "run.pool_overhead" and d.severity == "info"
    assert d.message.startswith("n_jobs=4 was probably slower than n_jobs=1")
    assert d.details["n_trials"] == 30 and d.details["wall_s"] > d.details["serial_estimate_s"]
    assert json.dumps(d.to_dict())


def test_diagnostic_is_never_a_python_warning(tmp_path, slow_pool, recwarn):
    _study(tmp_path).run(GRID, n_jobs=4, progress=False)
    assert not [w for w in recwarn if "slower than n_jobs=1" in str(w.message)]


def test_diagnostic_does_not_fire_for_serial(tmp_path, slow_pool):
    s = _study(tmp_path)
    s.run(GRID, n_jobs=1, progress=False)
    assert s.run_diagnostics == ()


def test_diagnostic_does_not_fire_for_a_20ms_strategy(tmp_path):
    s = _study(tmp_path, sleep=0.02)  # real pool: the median is far above the threshold
    s.run({"a": list(range(24))}, n_jobs=2, progress=False)
    assert s.run_diagnostics == ()


def test_diagnostic_stays_out_of_honest_and_changes_no_number(tmp_path, slow_pool):
    sa, sb = _study(tmp_path / "a"), _study(tmp_path / "b")
    a = sa.run(GRID, n_jobs=1, progress=False).honest().to_dict()
    b = sb.run(GRID, n_jobs=4, progress=False).honest().to_dict()
    assert sb.run_diagnostics and not sa.run_diagnostics
    assert "run.pool_overhead" not in json.dumps(b)
    for k in ("n_trials_raw", "n_trials_ok", "verdict_status", "flags", "psr", "dsr_raw_n", "pbo", "diagnostics"):
        assert a[k] == b[k], k


def test_diagnostic_is_logged_as_an_event(tmp_path, slow_pool):
    s = _study(tmp_path)
    s.run(GRID, n_jobs=4, progress=False)
    con = __import__("sqlite3").connect(next((tmp_path / "s").rglob("ledger.sqlite")))
    try:
        msgs = [r[0] for r in con.execute("select message from events")]
    finally:
        con.close()
    assert any("slower than n_jobs=1" in m for m in msgs)


def test_diagnostic_is_replaced_by_the_next_run(tmp_path, slow_pool):
    s = _study(tmp_path)
    s.run({"a": list(range(20))}, n_jobs=4, progress=False)
    assert _codes(s) == ["run.pool_overhead"]
    s.run({"a": list(range(20, 40))}, n_jobs=1, progress=False)
    assert _codes(s) == []


def test_diagnostic_skipped_for_auto_and_timeout(tmp_path, slow_pool):
    a, b = _study(tmp_path / "a"), _study(tmp_path / "b")
    a.run(GRID, n_jobs="auto", progress=False)
    b.run({"a": [1, 2, 3]}, n_jobs=2, timeout=30, progress=False)
    assert a.run_diagnostics == () and b.run_diagnostics == ()


# -- n_jobs="auto" ----------------------------------------------------------------------------------
@pytest.fixture
def spy_pool(monkeypatch):
    calls = []

    def fake(fn, data, tasks, n_jobs):
        calls.append((len(tasks), n_jobs))
        yield from run_serial(fn, data, tasks)
    monkeypatch.setattr(local_mod, "run_pool", fake)
    monkeypatch.setattr(local_mod.os, "cpu_count", lambda: 4)
    return calls


def _fake_durations(monkeypatch, seconds):
    from honestsweep.backends import serial
    real = serial.evaluate

    def ev(fn, data, params):
        r, err, _ = real(fn, data, params)
        return r, err, seconds
    monkeypatch.setattr(serial, "evaluate", ev)


def test_auto_picks_serial_for_a_cheap_strategy(tmp_path, monkeypatch, spy_pool):
    _fake_durations(monkeypatch, 1e-4)
    res = _study(tmp_path).run({"a": list(range(200))}, n_jobs="auto", progress=False)
    assert spy_pool == [] and len(res.trials) == 200


def test_auto_picks_the_pool_for_a_slow_strategy_and_records_the_probe(tmp_path, monkeypatch, spy_pool):
    _fake_durations(monkeypatch, 0.05)
    res = _study(tmp_path).run({"a": list(range(40))}, n_jobs="auto", progress=False)
    assert spy_pool == [(37, 4)]  # 3 probe trials ran in-process, the rest on 4 workers
    t = res.trials
    assert len(t) == 40 and t["status"].eq("ok").all()  # every trial recorded once, probes included


def test_auto_counts_every_trial_toward_n(tmp_path, monkeypatch, spy_pool):
    _fake_durations(monkeypatch, 0.05)
    a = _study(tmp_path / "a").run({"a": list(range(25))}, n_jobs="auto", progress=False)
    b = _study(tmp_path / "b").run({"a": list(range(25))}, n_jobs=1, progress=False)
    assert a.honest().to_dict() == b.honest().to_dict()  # same trials, same numbers


def test_auto_with_few_tasks_runs_only_the_probe(tmp_path, monkeypatch, spy_pool):
    _fake_durations(monkeypatch, 5.0)
    res = _study(tmp_path).run({"a": [1, 2, 3]}, n_jobs="auto", progress=False)
    assert spy_pool == [] and len(res.trials) == 3


def test_auto_probe_failures_still_count_as_probe_trials(tmp_path, monkeypatch, spy_pool):
    s = hs.Study("f", data=_data(), root=tmp_path / "f")

    @s.strategy
    def bad(data, a):
        raise RuntimeError("boom")
    _fake_durations(monkeypatch, 0.5)
    s.run({"a": list(range(10))}, n_jobs="auto", progress=False)
    assert spy_pool == [(7, 4)] and len(s.trials()) == 10


# -- validation: where n_jobs is checked --------------------------------------------------------------
def test_resolve_n_jobs_auto_only_when_allowed():
    assert resolve_n_jobs("auto", allow_auto=True) == "auto"
    with pytest.raises(UsageError, match="n_jobs='auto' is only supported by Study.run"):
        resolve_n_jobs("auto")
    for bad in ("AUTO", "Auto", " auto", "2", "", "all"):
        with pytest.raises(ValueError, match="n_jobs must be"):
            resolve_n_jobs(bad, allow_auto=True)
    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match=r"n_jobs must be a positive integer, -1 \(all CPUs\) or 'auto'"):
            resolve_n_jobs(bad, allow_auto=True)
    with pytest.raises(ValueError, match=r"n_jobs must be a positive integer or -1 \(all CPUs\), got 0"):
        resolve_n_jobs(0)  # the old text, unchanged, where auto is not offered


def test_integers_mean_what_they_did():
    import os
    assert resolve_n_jobs(None) == resolve_n_jobs(-1) == (os.cpu_count() or 1)
    assert resolve_n_jobs(3) == 3 and resolve_n_jobs(1) == 1


def test_study_rejects_bad_and_unsupported_auto_before_running(tmp_path):
    s = _study(tmp_path)
    for kw, match in [({"n_jobs": "AUTO"}, "n_jobs must be"),
                      ({"n_jobs": "auto", "backend": "ray"}, "only supported by Study.run"),
                      ({"n_jobs": "auto", "timeout": 5}, "only supported by Study.run")]:
        with pytest.raises(ValueError, match=match):
            s.run({"a": [1, 2]}, progress=False, **kw)
    assert len(s.trials()) == 0


def test_local_backend_rejects_auto_with_timeout_directly():
    with pytest.raises(UsageError, match="cannot be combined with timeout"):
        list(LocalBackend().run(lambda d, a: d["ret"], _data(), [(0, {"a": 1})], n_jobs="auto", timeout=5))


def test_optuna_adapter_rejects_auto():
    from honestsweep.adapters.optuna import _resolve_batch
    with pytest.raises(UsageError, match="only supported by Study.run"):
        _resolve_batch("auto")


def test_builder_is_registered_info():
    d = dg.pool_overhead(4, 3e-4, 0.98, 0.24, 200)
    assert d.code == "run.pool_overhead" and dg.CODES[d.code][0] == "info"
    assert "n_jobs=4 was probably slower than n_jobs=1 for trials of about 0.3 ms" in d.message
