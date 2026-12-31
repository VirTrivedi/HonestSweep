import sys

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.study import _resolve_progress


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2018-01-01", periods=100)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, 100)}, index=idx)


def strat(data, a):
    return data["ret"] * (1 + a / 100)


def slow(data, a):
    import time
    if a == 2:
        time.sleep(60)
    return data["ret"]


def mk(tmp_path, data, fn=strat, name="p"):
    s = hs.Study(name, data=data, root=tmp_path / name)
    s.strategy(fn)
    return s


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("HONESTSWEEP_PROGRESS", raising=False)


def _tty(monkeypatch, value):
    monkeypatch.setattr(sys.stderr, "isatty", lambda: value, raising=False)


def test_explicit_true_writes_bar_to_stderr_only(tmp_path, data, capfd):
    mk(tmp_path, data).run({"a": [1, 2]}, n_jobs=1, progress=True)
    out, err = capfd.readouterr()
    assert out == "" and "p:" in err


def test_explicit_false_is_silent(tmp_path, data, capfd):
    mk(tmp_path, data).run({"a": [1, 2]}, n_jobs=1, progress=False)
    assert capfd.readouterr() == ("", "")


def test_auto_non_tty_is_silent(tmp_path, data, capfd, monkeypatch):
    _tty(monkeypatch, False)
    mk(tmp_path, data).run({"a": [1, 2]}, n_jobs=1)
    assert capfd.readouterr() == ("", "")


def test_auto_tty_shows_bar_on_stderr(tmp_path, data, capfd, monkeypatch):
    _tty(monkeypatch, True)
    mk(tmp_path, data).run({"a": [1, 2]}, n_jobs=1)
    out, err = capfd.readouterr()
    assert out == "" and "p:" in err


def test_env_overrides_auto(tmp_path, data, capfd, monkeypatch):
    _tty(monkeypatch, False)
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", "1")
    mk(tmp_path, data, name="a").run({"a": [1, 2]}, n_jobs=1)
    assert "a:" in capfd.readouterr().err
    _tty(monkeypatch, True)
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", "0")
    mk(tmp_path, data, name="b").run({"a": [1, 2]}, n_jobs=1)
    assert capfd.readouterr() == ("", "")


def test_explicit_beats_env(tmp_path, data, capfd, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", "1")
    mk(tmp_path, data).run({"a": [1]}, n_jobs=1, progress=False)
    assert capfd.readouterr() == ("", "")
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", "0")
    mk(tmp_path, data, name="q").run({"a": [1]}, n_jobs=1, progress=True)
    assert "q:" in capfd.readouterr().err


@pytest.mark.parametrize("val,expected", [("1", True), ("true", True), ("0", False), ("off", False),
                                          (" 0 ", False)])
def test_env_values(monkeypatch, val, expected):
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", val)
    assert _resolve_progress(None) is expected


def test_invalid_env_falls_back_to_auto(monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", "banana")
    _tty(monkeypatch, True)
    assert _resolve_progress(None) is True
    _tty(monkeypatch, False)
    assert _resolve_progress(None) is False


def test_stderr_without_isatty_is_quiet(monkeypatch):
    class Bare:
        pass
    monkeypatch.setattr(sys, "stderr", Bare())
    assert _resolve_progress(None) is False


def test_timeout_path_quiet_and_stdout_clean(tmp_path, data, capfd, monkeypatch):
    _tty(monkeypatch, False)
    res = mk(tmp_path, data, slow).run({"a": [1, 2]}, n_jobs=2, timeout=1)
    out, err = capfd.readouterr()
    assert out == "" and "p:" not in err
    assert (res.trials.status == "failed").sum() == 1


def test_timeout_path_with_bar_keeps_stdout_clean(tmp_path, data, capfd):
    mk(tmp_path, data, slow).run({"a": [1, 2]}, n_jobs=2, timeout=1, progress=True)
    out, err = capfd.readouterr()
    assert out == "" and "p:" in err


def test_optuna_path(tmp_path, data, capfd, monkeypatch):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def space(trial):
        return {"a": trial.suggest_int("a", 1, 3)}

    def opt():
        return optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))

    _tty(monkeypatch, False)
    mk(tmp_path, data, name="o1").run(space, sampler=opt(), n_trials=3)
    assert capfd.readouterr() == ("", "")
    mk(tmp_path, data, name="o2").run(space, sampler=opt(), n_trials=3, progress=True)
    out, err = capfd.readouterr()
    assert out == "" and "o2:" in err
    monkeypatch.setenv("HONESTSWEEP_PROGRESS", "1")
    mk(tmp_path, data, name="o3").run(space, sampler=opt(), n_trials=2)
    assert "o3:" in capfd.readouterr().err


def test_notebook_shell_subclass_counts_as_notebook(monkeypatch):
    import types

    class ZMQInteractiveShell:
        pass

    class ColabShell(ZMQInteractiveShell):  # like google.colab._shell.Shell
        pass

    fake = types.ModuleType("IPython")
    fake.get_ipython = lambda: ColabShell()
    monkeypatch.setitem(sys.modules, "IPython", fake)
    monkeypatch.delenv("HONESTSWEEP_PROGRESS", raising=False)
    assert _resolve_progress(None) is True
    fake.get_ipython = lambda: object()
    monkeypatch.setattr(sys.stderr, "isatty", lambda: False, raising=False)
    assert _resolve_progress(None) is False
