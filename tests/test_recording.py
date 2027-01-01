"""recording.Recorder: a backend outcome becomes a ledger row, with no reading of error text."""
import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.backends.base import TrialOutcome
from honestsweep.recording import FAILURE_KIND, UNDEFINED_VOL_ERROR, Recorder
from honestsweep.stats import sharpe
from tests import strategies as S


@pytest.fixture
def study(tmp_path, make_data):
    s = hs.Study("t", data=make_data(100), root=tmp_path / "t")
    s.strategy(S.flaky)
    yield s
    s.close()


def _recorder(study, params, **kw):
    study._refresh_identity()
    keys = [study.trial_key(p) for p in params]
    return Recorder(study="t", code_id=study.code_hash, data_id=study.data_hash, run_id=7, version="9.9",
                    keys=keys, **kw), keys


def _series(values):
    return pd.Series(values, dtype=float)


@pytest.mark.parametrize("kind,expected", [("strategy", "strategy"), ("timeout", "timeout"), ("infra", "infra")])
def test_failure_kind_comes_from_outcome_kind_not_error_text(study, kind, expected):
    rec, _ = _recorder(study, [{"a": 1}])
    # text that would have fooled the old string matching, in every direction
    for text in ("timeout after 3s", "worker process died unexpectedly", "ValueError: x", None):
        out = rec.record(TrialOutcome(0, None, text, 0.5, kind))
        assert out.row["status"] == "failed" and out.row["failure_kind"] == expected
        assert out.row["error"] == text and out.returns is None and not out.ok
    assert FAILURE_KIND == {"strategy": "strategy", "timeout": "timeout", "infra": "infra"}


def test_ok_row_has_statistics_and_provenance(study):
    rec, keys = _recorder(study, [{"a": 1}, {"a": 2}], optuna_trials={})
    r = _series(np.random.default_rng(0).normal(0.001, 0.01, 50))
    out = rec.record(TrialOutcome(1, r, None, 0.25, "ok"))
    row = out.row
    assert out.ok and out.returns is r
    assert row["status"] == "ok" and row["n_obs"] == 50 and row["grid_pos"] == 1
    assert row["cache_key"] == keys[1].cache_key and row["params"] == keys[1].params_json
    assert row["sharpe"] == pytest.approx(sharpe(r.values)) and row["mean"] == pytest.approx(r.mean())
    assert row["std"] == pytest.approx(r.std(ddof=1))
    assert row["run_id"] == 7 and row["honestsweep_version"] == "9.9" and row["optuna_trial"] is None
    assert row["duration"] == 0.25 and row["started_at"] == row["finished_at"]
    assert "failure_kind" not in row


@pytest.mark.parametrize("values", [[0.0] * 30, [0.01] * 30, [0.0]])
def test_flat_or_single_observation_is_failed_undefined_vol(study, values):
    rec, _ = _recorder(study, [{"a": 1}])
    out = rec.record(TrialOutcome(0, _series(values), None, 0.1, "ok"))
    assert out.row["status"] == "failed" and out.row["failure_kind"] == "undefined_vol"
    assert out.row["error"] == UNDEFINED_VOL_ERROR
    assert out.returns is None and out.row["n_obs"] == len(values)  # statistics are kept on the row


def test_optuna_trial_number_is_attached_by_cache_key(study):
    params = [{"a": 1}, {"a": 2}]
    rec, keys = _recorder(study, params)
    rec.optuna_trials = {keys[1].cache_key: 4}
    r = _series(np.random.default_rng(1).normal(0, 0.01, 40))
    assert rec.record(TrialOutcome(0, r, None, 0, "ok")).row["optuna_trial"] is None
    assert rec.record(TrialOutcome(1, r, None, 0, "ok")).row["optuna_trial"] == 4
