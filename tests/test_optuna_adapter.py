import sys

import numpy as np
import pytest

import honestsweep as hs
from tests import strategies as S
from tests.helpers.study import mk, run_opt

optuna = pytest.importorskip("optuna")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def space(trial):
    return {"lookback": trial.suggest_int("lookback", 5, 8), "hold": trial.suggest_int("hold", 1, 2)}


def new_opt(seed=0):
    return optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=seed))


def test_counts_distinct_configs_and_repeats_are_cache_hits(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = run_opt(s, space, sampler=new_opt(), n_trials=30, progress=False)  # 8 possible configs
    t = s.trials()
    assert len(t) == len(t.cache_key.unique()) <= 8
    assert res.honest().n_trials_raw == len(t)
    n = len(t)
    run_opt(s, space, sampler=new_opt(), n_trials=10, progress=False)  # all cached
    assert len(s.trials()) == n


def test_optuna_trial_number_and_objective_told(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    run_opt(s, space, sampler=opt, n_trials=5, progress=False)
    t = s.trials()
    assert t.optuna_trial.notna().all()
    assert set(t.optuna_trial) <= set(range(5))
    for _, row in t.iterrows():
        assert opt.trials[int(row.optuna_trial)].value == pytest.approx(row.sharpe)


def test_failed_trials_tell_fail(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    opt = new_opt()
    run_opt(s, lambda tr: {"a": tr.suggest_int("a", 3, 3)}, sampler=opt, n_trials=2, progress=False)
    assert all(t.state == optuna.trial.TrialState.FAIL for t in opt.trials)
    assert set(s.trials().status) == {"failed"}
    assert s.trials().optuna_trial.notna().all()


def test_honest_after_adaptive_search(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    res = run_opt(s, space, sampler=new_opt(), n_trials=12, progress=False)
    h = res.honest()
    assert h.n_trials_raw == len(s.trials())
    assert np.isfinite(h.psr)


def test_bad_arguments(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ValueError):
        run_opt(s, space, sampler=new_opt(), progress=False)
    with pytest.raises(TypeError):
        run_opt(s, {"lookback": [5]}, sampler=new_opt(), n_trials=1, progress=False)
    with pytest.raises(ValueError):
        run_opt(s, space, sampler=optuna.create_study(direction="minimize"), n_trials=1, progress=False)


def test_missing_optuna_error(tmp_path, data, monkeypatch):
    monkeypatch.setitem(sys.modules, "optuna", None)
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ImportError, match=r"pip install honestsweep\[optuna\]"):
        run_opt(s, space, sampler=object(), n_trials=1, progress=False)


def a_space(lo, hi):
    return lambda tr: {"a": tr.suggest_int("a", lo, hi)}


def test_study_run_no_longer_takes_sampler(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    for kw in ({"sampler": new_opt()}, {"n_trials": 3}):
        with pytest.raises(TypeError, match=r"no longer takes .*run_optuna\(study, optuna_study, space, n_trials"):
            s.run(space, progress=False, **kw)
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        s.run({"lookback": [5]}, bogus=1)
    assert len(s.trials()) == 0


def test_bad_periods_per_year_rejected_before_any_ask(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    with pytest.raises(ValueError, match="periods_per_year"):
        run_opt(s, space, sampler=opt, n_trials=2, periods_per_year=0, progress=False)
    assert len(opt.trials) == 0 and len(s.trials()) == 0


@pytest.mark.parametrize("bad", [0, -2, 1.5, True, "2"])
def test_sampler_bad_n_jobs(tmp_path, data, bad):
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ValueError, match="n_jobs must be"):
        run_opt(s, space, sampler=new_opt(), n_trials=2, n_jobs=bad, progress=False)


@pytest.mark.parametrize("bad", [0, -1, "5", True, float("inf")])
def test_sampler_bad_timeout(tmp_path, data, bad):
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ValueError, match="timeout must be"):
        run_opt(s, space, sampler=new_opt(), n_trials=2, timeout=bad, progress=False)
    assert len(s.trials()) == 0


def test_parallel_batches_count_and_state(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    res = run_opt(s, space, sampler=opt, n_trials=7, n_jobs=3, progress=False)  # batches 3, 3, 1
    t = s.trials()
    assert len(opt.trials) == 7
    assert all(tr.state == optuna.trial.TrialState.COMPLETE for tr in opt.trials)
    assert len(t) == len(t.cache_key.unique())
    assert t.optuna_trial.notna().all()
    assert res.honest().n_trials_raw == len(t)
    for _, row in t.iterrows():
        assert opt.trials[int(row.optuna_trial)].value == pytest.approx(row.sharpe)
    # every Optuna trial's value matches the ledger result of its config
    by_key = {r.cache_key: r.sharpe for r in t.itertuples()}
    for tr in opt.trials:
        k = s.trial_key({"lookback": tr.params["lookback"], "hold": tr.params["hold"]}).cache_key
        assert tr.value == pytest.approx(by_key[k])


def test_duplicate_in_batch_runs_once_and_both_told(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    one = lambda tr: {"lookback": tr.suggest_int("lookback", 5, 5), "hold": 1}
    run_opt(s, one, sampler=opt, n_trials=4, n_jobs=4, progress=False)
    assert len(s.trials()) == 1
    assert len(opt.trials) == 4
    assert all(tr.state == optuna.trial.TrialState.COMPLETE for tr in opt.trials)
    assert len({tr.value for tr in opt.trials}) == 1


def test_parallel_resume_with_persistent_study_is_cached(tmp_path, data):
    storage = f"sqlite:///{tmp_path / 'o.db'}"
    s = mk(tmp_path, data, S.momentum)
    o1 = optuna.create_study(direction="maximize", storage=storage, study_name="x",
                             sampler=optuna.samplers.RandomSampler(seed=1))
    run_opt(s, space, sampler=o1, n_trials=6, n_jobs=2, progress=False)
    n = len(s.trials())
    o2 = optuna.load_study(study_name="x", storage=storage, sampler=optuna.samplers.RandomSampler(seed=2))
    run_opt(s, space, sampler=o2, n_trials=6, n_jobs=2, progress=False)
    assert len(o2.trials) == 12
    assert not [tr for tr in o2.trials if tr.state == optuna.trial.TrialState.RUNNING]
    t = s.trials()
    assert len(t) == len(t.cache_key.unique()) <= 8 and len(t) >= n


def test_parallel_failed_trials_counted_and_told_fail(tmp_path, data):
    s = mk(tmp_path, data, S.flaky)
    opt = new_opt()
    run_opt(s, lambda tr: {"a": tr.suggest_int("a", 3, 3)}, sampler=opt, n_trials=3, n_jobs=3, progress=False)
    assert all(t.state == optuna.trial.TrialState.FAIL for t in opt.trials) and len(opt.trials) == 3
    t = s.trials()
    assert set(t.status) == {"failed"} and len(t) == 1 and t.optuna_trial.notna().all()


def test_default_is_sequential(tmp_path, data):
    """No n_jobs: each proposal sees earlier results (batch of 1), same as before."""
    s = mk(tmp_path, data, S.momentum)
    seen = []

    def sp(tr):
        seen.append(sum(1 for t in tr.study.trials if t.state.is_finished()))
        return space(tr)

    run_opt(s, sp, sampler=new_opt(), n_trials=4, progress=False)
    assert seen == [0, 1, 2, 3]
    seen.clear()
    s2 = mk(tmp_path / "b", data, S.momentum)
    run_opt(s2, sp, sampler=new_opt(), n_trials=4, n_jobs=2, progress=False)
    assert seen == [0, 0, 2, 2]


def test_space_error_leaves_no_running_trials(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    calls = []

    def bad_space(tr):
        calls.append(1)
        if len(calls) == 3:
            raise KeyError("oops")
        return space(tr)

    with pytest.raises(KeyError):
        run_opt(s, bad_space, sampler=opt, n_trials=4, n_jobs=4, progress=False)
    assert len(opt.trials) == 3
    assert all(tr.state == optuna.trial.TrialState.FAIL for tr in opt.trials)
    assert len(s.trials()) == 0


def test_space_keyboard_interrupt_leaves_no_running_trials(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    calls = []

    def interrupted_space(tr):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return space(tr)

    with pytest.raises(KeyboardInterrupt):
        run_opt(s, interrupted_space, sampler=opt, n_trials=4, n_jobs=4, progress=False)
    assert len(opt.trials) == 2
    assert all(tr.state == optuna.trial.TrialState.FAIL for tr in opt.trials)


def test_keyboard_interrupt_cleans_optuna_state(tmp_path, data, monkeypatch):
    s = mk(tmp_path, data, S.momentum)
    opt = new_opt()
    real = hs.Study.run

    def boom(self, *a, **k):
        if k.get("sampler") is None and len(a) and isinstance(a[0], list):
            raise KeyboardInterrupt
        return real(self, *a, **k)

    monkeypatch.setattr(hs.Study, "run", boom)
    with pytest.raises(KeyboardInterrupt):
        run_opt(s, space, sampler=opt, n_trials=4, n_jobs=2, progress=False)
    assert len(opt.trials) == 2
    assert all(tr.state == optuna.trial.TrialState.FAIL for tr in opt.trials)
    assert len(s.trials()) == 0


def test_timeout_fails_hung_trial_counted_and_told_fail(tmp_path, data):
    s = mk(tmp_path, data, S.hang_on_3)
    opt = new_opt()
    for a in (1, 2, 3):
        opt.enqueue_trial({"a": a})
    run_opt(s, a_space(1, 3), sampler=opt, n_trials=3, n_jobs=3, timeout=2, progress=False)
    t = s.trials()
    assert len(t) == 3 and t.optuna_trial.notna().all()
    bad = t[t.status == "failed"]
    assert len(bad) == 1 and bad.iloc[0].error == "timeout after 2s"
    states = sorted(tr.state.name for tr in opt.trials)
    assert states == ["COMPLETE", "COMPLETE", "FAIL"]
    failed_trial = next(tr for tr in opt.trials if tr.state == optuna.trial.TrialState.FAIL)
    assert failed_trial.params["a"] == 3
    assert s.run({"a": [1]}, progress=False).honest().n_trials_raw == 3


def test_timeout_sequential_default(tmp_path, data):
    s = mk(tmp_path, data, S.hang_on_3)
    opt = new_opt()
    for a in (2, 3):
        opt.enqueue_trial({"a": a})
    run_opt(s, a_space(2, 3), sampler=opt, n_trials=2, timeout=2, progress=False)
    assert sorted(s.trials().status) == ["failed", "ok"]


def test_guide_design_notes_match_behavior(tmp_path, data):
    from pathlib import Path
    guide = (Path(__file__).resolve().parents[1] / "docs" / "guide.md").read_text(encoding="utf-8")
    assert "### Design notes" in guide
    assert "`space(trial)` callable" in guide and "`n_trials` is required" in guide
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(ValueError, match="n_trials"):
        run_opt(s, space, sampler=new_opt(), progress=False)
