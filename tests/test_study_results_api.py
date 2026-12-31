import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from tests import strategies as S

GRID = {"lookback": [5, 10, 20], "hold": [1, 5]}


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=400)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 400)}, index=idx)


def mk(tmp_path, data, fn):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(fn)
    return s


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


def test_no_strategy_or_no_data(tmp_path, data):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    with pytest.raises(RuntimeError, match="no strategy registered"):
        s.results()
    s2 = hs.Study("t", root=tmp_path / "t")
    s2.strategy(S.momentum)
    with pytest.raises(RuntimeError, match="data="):
        s2.results()


def test_results_and_honest_match_run(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = s.run(GRID, n_jobs=1, progress=False)
    r2 = s.results()
    assert r2.ppy == res.ppy
    assert r2.honest().to_dict() == res.honest().to_dict()
    assert s.honest().to_dict() == res.honest().to_dict()
    assert list(r2.trials["cache_key"]) == list(res.trials["cache_key"])
    n = len(s.trials())
    s.results(); s.honest()
    assert len(s.trials()) == n  # runs nothing


def test_failed_trials_in_trials_and_n(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False)
    t = s.trials()
    assert len(t) == 4
    f = t[t["status"] == "failed"]
    assert len(f) == 1 and "boom" in f.iloc[0]["error"]
    assert s.honest().n_trials_raw == 4


def test_only_failed_means_nothing_cached(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    s.run({"a": [3]}, n_jobs=1, progress=False)
    assert len(s.trials()) == 1
    with pytest.raises(ValueError, match="nothing cached"):
        s.results()


def test_edited_code_gives_distinct_code_hash_rows(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    s.strategy(S.momentum_edited)
    with pytest.raises(ValueError, match="nothing cached"):  # new code, nothing run yet
        s.results()
    s.run(GRID, n_jobs=1, progress=False)
    t = s.trials()
    assert len(t) == 12 and t["code_hash"].nunique() == 2
    assert s.honest().n_trials_raw == 12  # N counts both code versions


def test_reopened_study(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = s.run(GRID, n_jobs=1, progress=False)
    s2 = hs.Study.open("t", data=data, root=tmp_path / "t")
    assert len(s2.trials()) == 6
    with pytest.raises(RuntimeError, match="no strategy registered"):
        s2.results()
    s2.strategy(S.momentum)
    assert s2.honest().to_dict() == res.honest().to_dict()


def test_other_data_is_not_cached(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    s2 = hs.Study("t", data=data.iloc[:300], root=tmp_path / "t")
    s2.strategy(S.momentum)
    with pytest.raises(ValueError, match="nothing cached"):
        s2.results()
