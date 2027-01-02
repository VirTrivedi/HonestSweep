"""The ``proposals`` table (0.5.0): created with a new study, append-only, JSON round trip, never part of N;
and ``analysis.origin`` (grid / optuna / proposed, derived from trials + proposals)."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.analysis.origin import derive_origin, n_adaptive
from honestsweep.errors import UsageError
from honestsweep.store import Ledger
from honestsweep.store.schema import DDL, PROPOSALS_DDL, TABLES
from tests.helpers import store as raw


def strat(data, n):
    return data["ret"] * (1 + n / 10)


@pytest.fixture
def study(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=60)
    data = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 60)}, index=idx)
    s = hs.Study("p", data=data, root=tmp_path / "p")
    s.strategy(strat)
    s.run({"n": [1, 2, 3]}, n_jobs=1, progress=False)
    yield s
    raw.close(s)


def cfg(key, **kw):
    return {"cache_key": key, "params": kw, "reason": "midpoint"}


def test_schema_constants():
    assert "proposals" not in TABLES  # a 0.4.x ledger has no such table and must keep validating
    assert set(PROPOSALS_DDL) <= set(DDL)
    assert all("IF NOT EXISTS" in s for s in PROPOSALS_DDL)


def test_new_study_has_the_table_and_triggers(study):
    names = {r[0] for r in raw.sql(study.root, "SELECT name FROM sqlite_master WHERE name LIKE 'proposals%'")}
    assert names == {"proposals", "proposals_no_update", "proposals_no_delete"}
    assert study.ledger.proposals().empty


def test_round_trip_and_json(study):
    led = study.ledger
    pid = led.add_proposal("refine", {"n_trials": 3, "last_trial_id": 3, "centre": "k"},
                           [cfg("k1", n=1.5), cfg("k2", n=np.int64(2), w=np.array([1.0, 2.0]), t=(1, 2))], {"note": "x", "edited": False}, run_id=2)
    assert pid == 1
    led.add_proposal("extend", {"last_trial_id": 3}, [])
    df = led.proposals()
    assert df["id"].tolist() == [1, 2] and df["kind"].tolist() == ["refine", "extend"]
    assert df["run_id"][0] == 2 and df["run_id"][1] is None or pd.isna(df["run_id"][1])
    assert df["basis"][0] == {"n_trials": 3, "last_trial_id": 3, "centre": "k"}
    assert df["configs"][0][1] == {
        "cache_key": "k2", "params": {"n": 2, "w": [1.0, 2.0], "t": [1, 2]}, "reason": "midpoint"}  # numpy -> plain
    assert df["options"][0] == {"note": "x", "edited": False} and df["options"][1] == {}
    assert df["configs"][1] == [] and df["ts"].notna().all()
    stored = raw.sql(study.root, "SELECT basis FROM proposals WHERE id=1")[0][0]
    assert stored == json.dumps(json.loads(stored), sort_keys=True)  # stable text


def test_append_only(study):
    study.ledger.add_proposal("refine", {}, [cfg("k")])
    with pytest.raises(sqlite3.DatabaseError, match="proposals is append-only"):
        raw.sql(study.root, "UPDATE proposals SET kind='x'")
    with pytest.raises(sqlite3.DatabaseError, match="proposals is append-only"):
        raw.sql(study.root, "DELETE FROM proposals")
    assert len(study.ledger.proposals()) == 1


@pytest.mark.parametrize("args", [
    ("", {}, [cfg("k")]), ("  ", {}, [cfg("k")]), (None, {}, []),
    ("refine", [], []), ("refine", {}, {}), ("refine", {}, ["k"]), ("refine", {}, [{"params": {}}]),
    ("refine", {}, [{"cache_key": 3}]),
    ("refine", {"x": float("nan")}, []), ("refine", {"x": float("inf")}, []),
])
def test_invalid_proposals_are_refused_and_write_nothing(study, args):
    with pytest.raises(UsageError):
        study.ledger.add_proposal(*args)
    assert study.ledger.proposals().empty


@pytest.mark.parametrize("params", [{"s": {1, 2}}, {"p": Path("x")}, {(1, 2): 3}, {1: 1, "1": 2},
                                    {"ts": pd.Timestamp("2020-01-01")}, {"o": object()}])
def test_values_with_no_json_form_are_refused_not_stringified(study, params):
    with pytest.raises(UsageError):
        study.ledger.add_proposal("refine", {}, [{"cache_key": "k", "params": params}])
    with pytest.raises(UsageError):
        study.ledger.add_proposal("refine", {"basis": params}, [])
    assert study.ledger.proposals().empty


def test_numpy_nan_and_deep_nesting_are_refused(study):
    with pytest.raises(UsageError):
        study.ledger.add_proposal("refine", {"x": np.float64("nan")}, [])
    deep: object = 1
    for _ in range(5000):
        deep = [deep]
    with pytest.raises(UsageError):
        study.ledger.add_proposal("refine", {"x": deep}, [])


def test_duplicate_cache_keys_bad_run_id_and_size_are_refused(study):
    led = study.ledger
    with pytest.raises(UsageError, match="twice"):
        led.add_proposal("refine", {}, [cfg("k"), cfg("k")])
    for bad in ("a", 1.5, True):
        with pytest.raises(UsageError, match="run_id"):
            led.add_proposal("refine", {}, [cfg("k")], run_id=bad)
    with pytest.raises(UsageError, match="MiB"):
        led.add_proposal("refine", {"blob": "x" * (9 * 1024 * 1024)}, [])
    assert led.proposals().empty
    assert led.add_proposal("refine", {}, [], run_id=2) == 1


def test_options_must_be_a_dict(study):
    with pytest.raises(UsageError):
        study.ledger.add_proposal("refine", {}, [], options=[1])


def test_proposals_change_no_count_and_no_signature(study):
    led = study.ledger
    before = (led.signature(), led.count_rows(), led.count_trials(), led.count_trials(external=True))
    led.add_proposal("refine", {"last_trial_id": 3}, [cfg("a"), cfg("b")])
    led.add_proposal("coarse_to_fine", {"last_trial_id": 3, "stage": 2}, [cfg("a")])
    assert (led.signature(), led.count_rows(), led.count_trials(), led.count_trials(external=True)) == before
    assert study.run({"n": [1, 2, 3]}, n_jobs=1, progress=False).honest().n_trials_raw == 3


def test_reset_leaves_proposals_with_the_old_history(study):
    study.ledger.add_proposal("refine", {"last_trial_id": 3}, [cfg("k")])
    aside = study.reset(confirm=True)
    assert study.ledger.proposals().empty
    with Ledger(aside) as old:
        assert len(old.proposals()) == 1
    # and the new study still has a working table
    assert study.ledger.add_proposal("refine", {}, [cfg("k")]) == 1


def test_a_refused_proposal_does_not_create_the_table_on_an_old_shaped_ledger(tmp_path):
    """Validation runs before the write transaction, so a refused call leaves an old ledger unchanged."""
    with Ledger(tmp_path / "s") as led:
        raw.sql(led, "DROP TRIGGER proposals_no_update", "DROP TRIGGER proposals_no_delete", "DROP TABLE proposals")
        with pytest.raises(UsageError):
            led.add_proposal("refine", {}, [{"params": 1}])  # refused before any transaction
        names = {r[0] for r in raw.sql(led, "SELECT name FROM sqlite_master WHERE type='table'")}
        assert "proposals" not in names
        led.add_proposal("refine", {}, [cfg("k")])  # now lazily created
        assert len(led.proposals()) == 1


# -- origin ---------------------------------------------------------------------------
def trials(rows):
    """rows: (trial_id, cache_key, status, optuna_trial)"""
    return pd.DataFrame(rows, columns=["trial_id", "cache_key", "status", "optuna_trial"])


def props(*items):
    """items: (last_trial_id, [keys]) -> a proposals frame"""
    return pd.DataFrame({"basis": [{"last_trial_id": last} for last, _ in items],
                         "configs": [[cfg(k) for k in keys] for _, keys in items]})


def test_origin_of_an_empty_ledger():
    out = derive_origin(trials([]), props())
    assert out.empty and out.index.name == "cache_key"


def test_grid_optuna_and_proposed():
    t = trials([(1, "g", "ok", None), (2, "o", "ok", 0), (3, "p", "ok", None), (4, "p2", "ok", None)])
    out = derive_origin(t, props((2, ["p", "p2"])))
    assert out.to_dict() == {"g": "grid", "o": "optuna", "p": "proposed", "p2": "proposed"}
    assert list(out.index) == ["g", "o", "p", "p2"]
    assert n_adaptive(out) == 3


def test_no_proposals_means_grid_or_optuna_only():
    t = trials([(1, "a", "ok", None), (2, "b", "ok", 7)])
    for empty in (None, props()):
        assert derive_origin(t, empty).to_dict() == {"a": "grid", "b": "optuna"}


def test_already_run_before_it_was_proposed_keeps_its_origin():
    t = trials([(1, "a", "ok", None), (5, "a", "ok", None), (6, "b", "ok", None)])  # a: forced rerun after proposal
    assert derive_origin(t, props((4, ["a", "b"]))).to_dict() == {"a": "grid", "b": "proposed"}


def test_failed_first_then_proposed_is_grid():
    t = trials([(1, "a", "failed", None), (6, "a", "ok", None)])
    assert derive_origin(t, props((4, ["a"]))).to_dict() == {"a": "grid"}


def test_listed_but_never_run_is_absent_and_a_cache_hit_adds_nothing():
    t = trials([(1, "a", "ok", None)])
    assert "never_run" not in derive_origin(t, props((0, ["never_run"]))).index


def test_optuna_wins_over_proposed_and_is_judged_by_newest_ok_row():
    t = trials([(5, "a", "ok", 3), (6, "b", "ok", 1), (7, "b", "ok", None), (8, "b", "failed", 9)])
    out = derive_origin(t, props((4, ["a", "b"])))
    assert out.to_dict() == {"a": "optuna", "b": "proposed"}  # b's newest OK row has no optuna_trial


def test_a_failed_only_key_uses_its_newest_row():
    t = trials([(1, "a", "failed", 2)])
    assert derive_origin(t, None).to_dict() == {"a": "optuna"}


def test_the_boundary_is_strict_greater_than():
    t = trials([(4, "a", "ok", None), (5, "b", "ok", None)])
    assert derive_origin(t, props((4, ["a", "b"]))).to_dict() == {"a": "grid", "b": "proposed"}


def test_any_of_several_proposals_can_label_a_key():
    t = trials([(3, "a", "ok", None), (9, "b", "ok", None)])
    out = derive_origin(t, props((5, ["a"]), (2, ["a", "b"])))  # the second one covers a (3 > 2) and b
    assert out.to_dict() == {"a": "proposed", "b": "proposed"}


@pytest.mark.parametrize("basis", [{}, {"last_trial_id": None}, {"last_trial_id": "x"}, {"last_trial_id": True}])
def test_a_malformed_basis_proves_nothing(basis):
    p = pd.DataFrame({"basis": [basis], "configs": [[cfg("a")]]})
    assert derive_origin(trials([(5, "a", "ok", None)]), p).to_dict() == {"a": "grid"}


def test_origin_from_a_real_ledger(study):
    led = study.ledger
    last = int(led.trials()["trial_id"].max())
    led.add_proposal("refine", {"last_trial_id": last}, [cfg(k) for k in led.trials()["cache_key"]])
    out = derive_origin(led.trials(), led.proposals())
    assert set(out) == {"grid"}  # everything was already in the ledger when proposed
