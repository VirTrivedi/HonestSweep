import sqlite3
import sys

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from tests import strategies as S

optuna = pytest.importorskip("optuna")
optuna.logging.set_verbosity(optuna.logging.WARNING)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=500)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 500)}, index=idx)


def mk(tmp_path, data, fn):
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(fn)
    return s


def space(trial):
    return {"lookback": trial.suggest_int("lookback", 5, 8), "hold": trial.suggest_int("hold", 1, 2)}


def new_opt(seed=0):
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed))


def test_counts_distinct_configs_and_repeats_are_cache_hits(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = s.run(space, sampler=new_opt(), n_trials=30, progress=False)  # 8 possible configs
    t = s.trials()
    assert len(t) == len(t.cache_key.unique()) <= 8
    assert res.honest().n_trials_raw == len(t)
    n = len(t)
    s.run(space, sampler=new_opt(), n_trials=10, progress=False)  # all cached
    assert len(s.trials()) == n


def test_optuna_trial_number_and_objective_told(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    s.run(space, sampler=opt, n_trials=5, progress=False)
    t = s.trials()
    assert t.optuna_trial.notna().all()
    assert set(t.optuna_trial) <= set(range(5))
    for _, row in t.iterrows():
        assert opt.trials[int(row.optuna_trial)].value == pytest.approx(row.sharpe)


def test_failed_trials_tell_fail(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    opt = new_opt()
    s.run(lambda tr: {"a": tr.suggest_int("a", 3, 3)}, sampler=opt, n_trials=2, progress=False)
    assert all(t.state == optuna.trial.TrialState.FAIL for t in opt.trials)
    assert set(s.trials().status) == {"failed"}
    assert s.trials().optuna_trial.notna().all()


def test_honest_after_adaptive_search(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = s.run(space, sampler=new_opt(), n_trials=12, progress=False)
    h = res.honest()
    assert h.n_trials_raw == len(s.trials())
    assert np.isfinite(h.psr)


def test_ledger_migration_adds_column(tmp_path):
    root = tmp_path / "old"
    (root / "returns").mkdir(parents=True)
    con = sqlite3.connect(root / "ledger.sqlite")
    con.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT, "
                "params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT, status TEXT, "
                "error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL, skew REAL, "
                "kurtosis REAL, started_at TEXT, finished_at TEXT, duration REAL, "
                "sweeplab_version TEXT, python_version TEXT, hostname TEXT)")
    con.commit()
    con.close()
    st = hs.Study("old", root=root)
    assert "optuna_trial" in st.trials().columns


def test_ledger_with_old_version_column_keeps_data(tmp_path):
    """Ledgers written under the working name `sweeplab` keep their rows and stay writable."""
    root = tmp_path / "old"
    (root / "returns").mkdir(parents=True)
    con = sqlite3.connect(root / "ledger.sqlite")
    con.execute("CREATE TABLE trials (trial_id INTEGER PRIMARY KEY AUTOINCREMENT, study TEXT, "
                "params TEXT, code_hash TEXT, data_hash TEXT, cache_key TEXT, status TEXT, "
                "error TEXT, n_obs INTEGER, sharpe REAL, mean REAL, std REAL, skew REAL, "
                "kurtosis REAL, started_at TEXT, finished_at TEXT, duration REAL, "
                "sweeplab_version TEXT, python_version TEXT, hostname TEXT)")
    con.execute("INSERT INTO trials (study, cache_key, status, sweeplab_version) "
                "VALUES ('old', 'k1', 'failed', '0.1.0.dev0')")
    con.commit()
    con.close()
    st = hs.Study("old", root=root)
    t = st.trials()
    assert "sweeplab_version" not in t.columns
    assert list(t["honestsweep_version"]) == ["0.1.0.dev0"]
    st.ledger.add({"study": "old", "cache_key": "k2", "status": "failed",
                   "honestsweep_version": "0.1.0.dev0"})
    assert len(st.trials()) == 2


def test_bad_arguments(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ValueError):
        s.run(space, sampler=new_opt(), progress=False)
    with pytest.raises(TypeError):
        s.run({"lookback": [5]}, sampler=new_opt(), n_trials=1, progress=False)
    with pytest.raises(ValueError):
        s.run(space, sampler=optuna.create_study(direction="minimize"), n_trials=1, progress=False)


def test_missing_optuna_error(tmp_path, data, monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ImportError, match=r"pip install honestsweep\[optuna\]"):
        s.run(space, sampler=object(), n_trials=1, progress=False)


def test_sampler_rejects_unsupported_backend_and_timeout(tmp_path):
    import numpy as np
    import pandas as pd
    import pytest

    import honestsweep as hs

    data = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 100)},
                        index=pd.bdate_range("2020-01-01", periods=100))
    s = hs.Study("t", data=data, root=tmp_path / "t")
    s.strategy(lambda d, a: d["ret"])
    with pytest.raises(ValueError, match="sampler="):
        s.run(lambda t: {"a": 1}, sampler=object(), n_trials=1, backend="ray")
    with pytest.raises(ValueError, match="sampler="):
        s.run(lambda t: {"a": 1}, sampler=object(), n_trials=1, timeout=5)
