import sqlite3

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.hashing import code_hash
from tests import strategies as S


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=400)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 400)}, index=idx)


GRID = {"lookback": [5, 10, 20, 40], "hold": [1, 5, 10]}


def _study(tmp_path, data, name):
    s = hs.Study("t", data=data, root=tmp_path / name)
    s.strategy(S.momentum)
    return s


def test_trial_order_independent_of_n_jobs(tmp_path, data):
    a = _study(tmp_path, data, "a").run(GRID, n_jobs=1, progress=False).trials
    b = _study(tmp_path, data, "b").run(GRID, n_jobs=3, progress=False).trials
    assert list(a.params) == list(b.params)


def test_honest_refreshes_after_more_runs(tmp_path, data):
    s = _study(tmp_path, data, "a")
    res = s.run({"lookback": [5, 10], "hold": [1]}, n_jobs=1, progress=False)
    assert res.honest().n_trials_raw == 2
    s.run(GRID, n_jobs=1, progress=False)
    assert res.honest().n_trials_raw == 12


def test_closure_and_default_values_change_hash():
    def make(k):
        def f(d, a):
            return d * k
        return f

    def with_default(d, a, k=1):
        return d * k

    def with_default2(d, a, k=2):
        return d * k

    assert code_hash(make(5)) == code_hash(make(5))
    assert code_hash(make(5)) != code_hash(make(7))
    assert code_hash(with_default) != code_hash(with_default2)


def test_closure_over_unhashable_object_is_stable():
    class Thing:
        pass

    def make(obj):
        def f(d, a):
            return d * (1 if obj else 2)
        return f

    assert code_hash(make(Thing())) == code_hash(make(Thing()))  # no per-process addresses


@pytest.mark.parametrize("bad", ["", ".", "..", "a/b", "../x"])
def test_invalid_study_names(bad, tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    with pytest.raises(ValueError, match="invalid study name"):
        hs.Study(bad)


def test_old_ledger_without_run_columns_is_migrated(tmp_path):
    root = tmp_path / "old"
    (root / "returns").mkdir(parents=True)
    con = sqlite3.connect(root / "ledger.sqlite")
    con.executescript("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT,"
                      " params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT, status TEXT);")
    con.commit()
    con.close()
    s = hs.Study.open("old", root=root)
    assert {"run_id", "grid_pos"} <= set(s.trials().columns)
