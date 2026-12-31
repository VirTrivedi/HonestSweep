import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from tests import strategies as S


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=500)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 500)}, index=idx)


GRID = {"lookback": [5, 10, 20, 40], "hold": [1, 5, 10]}


def mk(tmp_path, data, fn):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(fn)
    return s


def test_rerun_is_cache_hit_logic_edit_adds_trials(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12
    s.strategy(S.momentum_commented)  # comment/docstring/whitespace only
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12
    s.strategy(S.momentum_edited)  # real logic change
    res = s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 24
    assert res.honest().n_trials_raw == 24


def test_force_does_not_grow_n(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    s.run(GRID, n_jobs=1, progress=False, force=True)
    assert len(s.trials()) == 24  # history appended
    assert len(s.results().ok()) == 12
    assert s.honest().n_trials_raw == 12


def test_failures_recorded_and_sweep_continues(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False)
    t = s.trials()
    assert (t.status == "failed").sum() == 1 and (t.status == "ok").sum() == 3
    assert "boom" in t[t.status == "failed"].iloc[0]["error"]


def test_parallel_matches_serial(tmp_path, data):
    a = mk(tmp_path / "a", data, S.momentum).run(GRID, n_jobs=1, progress=False).trials
    b = mk(tmp_path / "b", data, S.momentum).run(GRID, n_jobs=2, progress=False).trials
    assert sorted(a.params) == sorted(b.params)
    assert np.allclose(a.sort_values("params").sharpe, b.sort_values("params").sharpe)


def test_resume_after_partial(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run({"lookback": [5, 10], "hold": [1]}, n_jobs=1, progress=False)
    s.run(GRID, n_jobs=1, progress=False)
    assert len(s.trials()) == 12  # only the 10 missing configs ran


def test_reopen_and_reset(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    s.run(GRID, n_jobs=1, progress=False)
    s2 = hs.Study.open("t", data=data, root=tmp_path / "t")
    assert len(s2.trials()) == 12
    with pytest.raises(ValueError):
        s2.reset()
    s2.reset(confirm=True)
    assert len(s2.trials()) == 0
