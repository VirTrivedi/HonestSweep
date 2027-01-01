"""The error tree: one root, builtin bases kept for a release, CLI exit codes read from the classes."""
from __future__ import annotations

import inspect
import sqlite3

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import errors
from honestsweep.cli import main
from honestsweep.errors import (
    AnalysisError,
    BackendUnavailableError,
    HonestSweepError,
    IdentityError,
    LedgerCorruptError,
    LedgerError,
    LedgerLostHistoryError,
    LedgerReadOnlyError,
    MissingDataError,
    NoSuccessfulTrialsError,
    StrategyNotRegisteredError,
    StudyNotFoundError,
    UnknownTrialError,
    UsageError,
    UsageTypeError,
    WorkerPoolError,
    exit_code_for,
)


def _data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"r": rng.normal(0.001, 0.01, 100)}, index=pd.bdate_range("2020-01-01", periods=100))


def strat(d, k=1):
    return d["r"] * k


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    return tmp_path


def test_every_exported_class_is_in_the_tree():
    for name in errors.__all__:
        obj = getattr(errors, name)
        if inspect.isclass(obj):
            assert issubclass(obj, HonestSweepError), name


@pytest.mark.parametrize("cls, builtins", [
    (UsageError, (ValueError,)), (UsageTypeError, (ValueError, TypeError)),
    (StrategyNotRegisteredError, (ValueError, RuntimeError)), (MissingDataError, (ValueError, RuntimeError)),
    (UnknownTrialError, (ValueError, KeyError)), (StudyNotFoundError, (FileNotFoundError, OSError)),
    (IdentityError, (ValueError,)), (LedgerError, (RuntimeError,)), (LedgerLostHistoryError, (RuntimeError,)),
    (LedgerReadOnlyError, (PermissionError, RuntimeError)), (LedgerCorruptError, (ValueError, RuntimeError)),
    (WorkerPoolError, (RuntimeError,)), (BackendUnavailableError, (ImportError,)),
    (AnalysisError, (ValueError,)), (NoSuccessfulTrialsError, (ValueError,)),
])
def test_builtin_bases_kept_for_one_release(cls, builtins):
    for b in builtins:
        assert issubclass(cls, b)
    with pytest.raises(builtins[-1]):
        raise cls("x")


def test_unknown_trial_message_is_not_repr_quoted():
    assert str(UnknownTrialError("no trial with cache_key 'abc'")) == "no trial with cache_key 'abc'"


def test_exit_codes_come_from_the_class():
    assert exit_code_for(UsageError("x")) == 2 and exit_code_for(UsageTypeError("x")) == 2
    assert exit_code_for(StudyNotFoundError("x")) == 1 and exit_code_for(LedgerError("x")) == 1
    assert exit_code_for(HonestSweepError("x")) == 1
    assert exit_code_for(ValueError("not ours")) == 1


def _study(home, name="s"):
    s = hs.Study(name, data=_data())
    s.strategy(strat)
    s.run({"k": [1, 2, 3]}, n_jobs=1, progress=False)
    return s


def test_study_sites_raise_the_classified_error(home):
    s = _study(home)
    with pytest.raises(UnknownTrialError):
        s.annotate({"k": 99}, "n")
    with pytest.raises(UnknownTrialError):
        s.annotate("nope", "n")
    with pytest.raises(UsageTypeError):
        s.annotate(3.5, "n")
    with pytest.raises(UsageError):
        s.reset()
    with pytest.raises(UsageError):
        s.run({"k": [1]}, backend="nope")
    with pytest.raises(StudyNotFoundError):
        hs.Study.open("missing")
    with pytest.raises(UsageError):
        hs.Study("a/b")
    bare = hs.Study("bare")
    with pytest.raises(StrategyNotRegisteredError):
        bare.run({"k": [1]})
    bare.strategy(strat)
    with pytest.raises(MissingDataError):
        bare.run({"k": [1]})
    with pytest.raises(MissingDataError):
        bare.results()


def test_analysis_and_backend_errors(home):
    s = hs.Study("empty", data=_data())
    s.strategy(lambda d, k=1: d["r"] * 0)  # flat series: every trial fails
    res = s.run({"k": [1, 2]}, n_jobs=1, progress=False)
    with pytest.raises(NoSuccessfulTrialsError):
        res.honest()
    with pytest.raises(AnalysisError):
        res.best()
    with pytest.raises(UsageError):
        s.run({"k": [1]}, timeout=-1)
    with pytest.raises(UsageError):
        s.run({"k": [1]}, periods_per_year=0)


def test_identity_errors(home):
    import threading

    from honestsweep.identity import canonical_params

    class Odd:
        def __init__(self):
            self.lock = threading.Lock()

    with pytest.raises(errors.UnstableParamError):
        canonical_params({"x": Odd()})
    assert canonical_params({"a": 1})

    def make(o):
        def f(d):
            return d * len(o)
        return f

    with pytest.raises(errors.UnstableCaptureError) as ei:
        _study(home).strategy(make(Odd()))
    assert isinstance(ei.value, errors.IdentityError) and "ignore_captures" in str(ei.value)


def test_ledger_errors(home):
    s = _study(home)
    with pytest.raises(LedgerCorruptError):
        s.ledger.load_returns("../x")
    s.ledger.readonly = True
    with pytest.raises(LedgerReadOnlyError):
        s.ledger.set_meta("a", "b")
    with pytest.raises(PermissionError):
        s.ledger.set_meta("a", "b")


def test_lost_history_is_a_ledger_lost_history_error(home):
    s = _study(home)
    db = s.ledger.db_path
    s.ledger.close()
    (home / "s" / "ledger.sqlite-wal").unlink(missing_ok=True)
    con = sqlite3.connect(db)
    with con:
        con.execute("DELETE FROM trials")
    con.close()
    with pytest.raises(LedgerLostHistoryError):
        hs.Study("s", data=_data())


def test_cli_exit_codes_and_messages(home, capsys):
    assert main(["show", "a/b"]) == 2
    assert "honestsweep: invalid study name" in capsys.readouterr().err
    assert main(["show", "nope"]) == 1
    assert "honestsweep: no study 'nope' under" in capsys.readouterr().err
    s = _study(home)
    s.ledger.set_meta("periods_per_year", "banana")
    assert main(["show", "s"]) == 1
    assert "ledger is corrupt" in capsys.readouterr().err
