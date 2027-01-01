"""Study.run after the recording/backend split: the recorded facts do not depend on the backend.

The same seeded sweep runs in-process and on a process pool and must leave the same rows (params,
status, failure kind, grid position, run id, N, honest() fields), and the documented semantics of
failed trials, duplicates, resume, force and external trials must hold. Floats compare with a
tolerance; no byte hashes are committed.
"""
import numpy as np
import pandas as pd
import pytest

import honestsweep as hs


@pytest.fixture
def data(make_data):
    return make_data(250)


def strat(data, a, b=0):
    if a == 3:
        raise ValueError("boom three")
    if a == 4:
        return data["ret"] * 0.0          # zero volatility
    return data["ret"].shift(a).fillna(0) * (1 + 0.1 * b) + 0.0005 * a


GRID = {"a": [1, 2, 3, 4, 6, 7], "b": [0, 1]}


def _facts(s):
    t = s.trials().sort_values(["run_id", "grid_pos"]).reset_index(drop=True)
    cols = ["params", "status", "failure_kind", "grid_pos", "run_id", "n_obs", "cache_key"]
    return t[cols], t[["sharpe", "mean", "std"]].to_numpy(dtype=float)


def _run(tmp_path, data, name, **kw):
    s = hs.Study(name, data=data, root=tmp_path / name)
    s.strategy(strat)
    s.run(GRID, progress=False, **kw)
    return s


def test_serial_and_pool_record_the_same_facts(tmp_path, data):
    with _run(tmp_path, data, "a", n_jobs=1) as a, _run(tmp_path, data, "b", n_jobs=2) as b:
        fa, na = _facts(a)
        fb, nb = _facts(b)
        pd.testing.assert_frame_equal(fa, fb)
        np.testing.assert_allclose(na, nb, rtol=1e-12, equal_nan=True)
        ha, hb = a.honest().to_dict(), b.honest().to_dict()
        for k in ("n_trials_raw", "n_trials_ok", "n_trials_external", "verdict_status", "flags"):
            assert ha[k] == hb[k], k
        for k in ("psr", "dsr_raw_n", "dsr_effective_n", "pbo", "var_sharpe"):
            assert ha[k] == pytest.approx(hb[k], rel=1e-9), k


def test_failure_kinds_and_counts(tmp_path, data):
    with _run(tmp_path, data, "a", n_jobs=1) as s:
        f, _ = _facts(s)
        kinds = dict(zip(f["params"], f["failure_kind"], strict=True))
        assert kinds['{"a":3,"b":0}'] == "strategy" and kinds['{"a":3,"b":1}'] == "strategy"
        assert kinds['{"a":4,"b":0}'] == "undefined_vol"
        assert f["status"].value_counts().to_dict() == {"ok": 8, "failed": 4}
        assert f["run_id"].nunique() == 1 and list(f["grid_pos"]) == list(range(12))
        h = s.honest()
        assert h.n_trials_raw == 12          # failed trials count towards N
        assert s.ledger.get_meta("periods_per_year") is not None


def test_resume_reruns_only_failures_and_force_never_adds_to_n(tmp_path, data):
    with _run(tmp_path, data, "a", n_jobs=1) as s:
        before = len(s.trials())
        s.run(GRID, progress=False, n_jobs=1)          # resume: ok trials cached, failed ones retried
        t = s.trials()
        assert len(t) == before + 4 and t[t.run_id == 2].status.eq("failed").all()
        n = s.honest().n_trials_raw
        s.run({"a": [1, 2], "b": [0]}, progress=False, n_jobs=1, force=True)
        t = s.trials()
        assert len(t[t.run_id == 3]) == 2 and (t[t.run_id == 3].status == "ok").all()
        assert s.honest().n_trials_raw == n
        s.add_external_trials(5, "elsewhere")
        assert s.honest().n_trials_raw == n + 5


def test_one_and_one_point_zero_are_distinct_and_duplicates_run_once(tmp_path, data):
    with hs.Study("d", data=data, root=tmp_path / "d") as s:
        s.strategy(strat)
        s.run([{"a": 1}, {"a": 1.0}, {"a": 1}, {"a": 2}], progress=False, n_jobs=1)
        t = s.trials()
        assert sorted(t["params"]) == ['{"a":1.0}', '{"a":1}', '{"a":2}']
        assert list(t["grid_pos"]) == [0, 1, 2]


@pytest.mark.parametrize("explicit", [None, 12, 52.5])
def test_periods_per_year_recorded_then_overwritten(tmp_path, data, explicit):
    with _run(tmp_path, data, "a", n_jobs=1, periods_per_year=explicit) as s:
        first = s.results().ppy
        assert first == explicit if explicit is not None else first > 0
        s.run({"a": [1]}, progress=False, n_jobs=1, periods_per_year=4)
        assert s.results().ppy == 4
        s.run({"a": [1]}, progress=False, n_jobs=1)     # no explicit value: re-inferred, not sticky
        assert s.results().ppy != 4


def test_ray_worker_loss_is_infra(tmp_path, data, monkeypatch):
    """A worker lost at the Ray level is an infra failure (kind), not a strategy error."""
    from honestsweep.backends import ray as rb
    from honestsweep.backends.base import TrialOutcome

    def fake_run_ray(fn, data, tasks, address=None, n_jobs=-1):
        for idx, _ in tasks:
            yield TrialOutcome(idx, None, "OSError: worker lost", 0.0, "infra")

    monkeypatch.setattr(rb, "run_ray", fake_run_ray)
    with hs.Study("r", data=data, root=tmp_path / "r") as s:
        s.strategy(strat)
        s.run({"a": [1, 2]}, backend="ray", progress=False)
        t = s.trials()
        assert (t.status == "failed").all() and (t.failure_kind == "infra").all()
