"""The supported seam for optimizer adapters (`Study.run_proposed`), the removed-keyword error,
the deprecated `run_optuna` alias and the recorder's guard."""
from __future__ import annotations

import inspect
import warnings

import pytest

import honestsweep as hs
from honestsweep.backends.base import TrialOutcome
from honestsweep.recording import Recorder
from tests import strategies as S
from tests.helpers.study import mk


def test_run_signature_is_honest():
    sig = inspect.signature(hs.Study.run)
    assert not any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
    assert list(sig.parameters) == ["self", "grid", "backend", "n_jobs", "periods_per_year", "force",
                                    "progress", "timeout", "ray_address", "share_data"]
    assert sig.parameters["progress"].default is None


@pytest.mark.parametrize("kw", ["sampler", "n_trials"])
def test_removed_keywords_name_the_adapter(tmp_path, data, kw):
    s = mk(tmp_path, data, S.momentum)
    with pytest.raises(TypeError, match=r"no longer takes " + kw + r"=.*honestsweep\.adapters\.optuna\.run\(study"):
        s.run({"lookback": [5]}, **{kw: 3})
    with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
        s.run({"lookback": [5]}, bogus=1)
    s.close()


def test_run_proposed_records_optuna_trial_and_caches(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    cfgs = [{"lookback": 5, "hold": 1}, {"lookback": 6, "hold": 1}]
    keys = [s.trial_key(c).cache_key for c in cfgs]
    res = s.run_proposed(cfgs, n_jobs=1, progress=False, optuna_trials={keys[0]: 4, keys[1]: 9})
    t = s.trials().sort_values("grid_pos")
    assert list(t.optuna_trial) == [4, 9] and list(t.run_id) == [1, 1]
    assert res.n_trials() == 2
    s.run_proposed(cfgs, n_jobs=1, progress=False, new_snapshot=False, optuna_trials={keys[0]: 5})
    assert len(s.trials()) == 2          # cache hits add no row, and no optuna number
    assert list(s.trials().sort_values("grid_pos").optuna_trial) == [4, 9]
    s.close()


def test_run_proposed_has_no_backend_and_checks_arguments(tmp_path, data):
    s = mk(tmp_path, data, S.momentum)
    assert "backend" not in inspect.signature(hs.Study.run_proposed).parameters
    with pytest.raises(ValueError):
        s.run_proposed([{"lookback": 5}], n_jobs=0, progress=False)
    s.close()


def test_run_optuna_is_a_deprecated_alias(tmp_path, data):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    from honestsweep.adapters.optuna import run, run_optuna
    s = mk(tmp_path, data, S.momentum)
    o = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    with pytest.warns(DeprecationWarning, match=r"adapters\.optuna\.run"):
        res = run_optuna(s, o, lambda t: {"lookback": t.suggest_int("lookback", 5, 7), "hold": 1}, 3, progress=False)
    assert res.n_trials() >= 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run(s, o, lambda t: {"lookback": 5, "hold": 1}, 1, progress=False)   # no warning
    s.close()


def test_recorder_ok_outcome_without_returns_is_failed_infra(tmp_path, make_data):
    s = hs.Study("t", data=make_data(100), root=tmp_path / "t")
    s.strategy(S.flaky)
    s._refresh_identity()
    key = s.trial_key({"a": 1})
    rec = Recorder(study="t", code_id=s.code_hash, data_id=s.data_hash, run_id=1, version="9", keys=[key])
    out = rec.record(TrialOutcome(0, None, None, 0.1, "ok"))
    assert out.row["status"] == "failed" and out.row["failure_kind"] == "infra" and not out.ok
    assert "without returns" in out.row["error"]
    s.close()
