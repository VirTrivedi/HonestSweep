"""Study semantics, organised by behaviour (ledger, cache, force, failures, parallelism, reopen).

Merged from test_study.py, test_study_results_api.py and the Study half of test_fixes.py;
weaker or exact copies in test_qa_study.py were folded in. Hashing and migration pins live in
test_fixes.py / test_stable_hashing.py and are deliberately not here.
"""
import pytest

import honestsweep as hs
from tests import strategies as S
from tests.helpers.study import mk

GRID = {"lookback": [5, 10, 20, 40], "hold": [1, 5, 10]}  # 12 configs
SMALL = {"lookback": [5, 10, 20], "hold": [1, 5]}  # 6 configs


@pytest.fixture
def data(make_data):
    return make_data(400)


# ------------------------------------------------------------------ cache / rerun
def test_rerun_is_cache_hit_logic_edit_adds_trials(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12
    rev = {k: list(reversed(v)) for k, v in GRID.items()}
    s.run(rev, n_jobs=1, progress=False)  # grid order does not matter
    assert len(s.trials()) == 12
    s.strategy(S.momentum_commented)  # comment/docstring/whitespace only
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12
    s.strategy(S.momentum_edited)  # real logic change
    res = s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 24
    assert res.honest().n_trials_raw == 24


def test_overlapping_grid_adds_only_new(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run({"lookback": [5, 10], "hold": [1]}, n_jobs=1, progress=False)
    r = s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12  # only the 10 missing configs ran
    assert r.honest().n_trials_raw == 12


def test_edited_code_gives_distinct_code_hash_rows(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(SMALL, n_jobs=1, progress=False)
    s.strategy(S.momentum_edited)
    with pytest.raises(ValueError, match="nothing cached"):  # new code, nothing run yet
        s.results()
    s.run(SMALL, n_jobs=1, progress=False)
    t = s.trials()
    assert len(t) == 12 and t["code_hash"].nunique() == 2
    assert s.honest().n_trials_raw == 12  # N counts both code versions


def test_other_data_is_not_cached(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(SMALL, n_jobs=1, progress=False)
    s2 = hs.Study("t", data=data.iloc[:300], root=tmp_path / "t")
    s2.strategy(S.momentum)
    with pytest.raises(ValueError, match="nothing cached"):
        s2.results()


# ------------------------------------------------------------------ force
def test_force_does_not_grow_n(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    s.run(GRID, n_jobs=1, progress=False, force=True)
    assert len(s.trials()) == 24  # history appended
    assert len(s.results().ok()) == 12
    assert s.honest().n_trials_raw == 12


# ------------------------------------------------------------------ failures
def test_failed_trials_in_trials_and_n(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False)  # the sweep continues past the failure
    t = s.trials()
    assert len(t) == 4 and (t["status"] == "ok").sum() == 3
    f = t[t["status"] == "failed"]
    assert len(f) == 1 and "boom" in f.iloc[0]["error"]
    assert s.honest().n_trials_raw == 4


def test_only_failed_means_nothing_cached(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    s.run({"a": [3]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 1
    with pytest.raises(ValueError, match="nothing cached"):
        s.results()


# ------------------------------------------------------------------ parallel == serial
def test_parallel_equals_serial(tmp_path, data):
    """Same trials, in the same order, with the same numbers, for any n_jobs."""
    out = {}
    for nj in (1, 3, -1):
        r = mk(tmp_path, data, S.momentum, f"n{nj}").run(GRID, n_jobs=nj, progress=False)
        h = r.honest()
        out[nj] = (list(r.trials["params"]), r.trials["sharpe"].round(12).tolist(),
                   list(r.trials["code_hash"]), round(h.dsr_raw_n, 10), h.n_trials_raw)
    assert out[1] == out[3] == out[-1]


# ------------------------------------------------------------------ results() / honest()
def test_empty_study(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    t = s.trials()
    assert len(t) == 0
    assert {"code_hash", "params", "status", "error", "duration", "honestsweep_version",
            "run_id", "grid_pos"} <= set(t.columns)
    with pytest.raises(ValueError, match="nothing cached"):
        s.results()
    with pytest.raises(ValueError, match="nothing cached"):
        s.honest()


def test_results_and_honest_match_run(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = s.run(SMALL, n_jobs=1, progress=False)
    r2 = s.results()
    assert r2.ppy == res.ppy
    assert r2.honest().to_dict() == res.honest().to_dict()
    assert s.honest().to_dict() == res.honest().to_dict()
    assert list(r2.trials["cache_key"]) == list(res.trials["cache_key"])
    n = len(s.trials())
    s.results()
    s.honest()
    assert len(s.trials()) == n  # runs nothing


# ------------------------------------------------------------------ reopen / no strategy
def test_no_strategy_or_no_data(tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    with pytest.raises(RuntimeError, match="no strategy registered"):
        s.results()
    s2 = hs.Study("t", root=tmp_path / "t")
    s2.strategy(S.momentum)
    with pytest.raises(RuntimeError, match="data="):
        s2.results()


def test_reopened_study(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = s.run(SMALL, n_jobs=1, progress=False)
    s2 = hs.Study.open("t", data=data, root=tmp_path / "t")
    assert len(s2.trials()) == 6
    with pytest.raises(RuntimeError, match="no strategy registered"):
        s2.results()
    s2.strategy(S.momentum)
    assert s2.honest().to_dict() == res.honest().to_dict()


# ------------------------------------------------------------------ names
@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../x"])
def test_invalid_study_names(bad, tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="invalid study name"):
        hs.Study(bad)
