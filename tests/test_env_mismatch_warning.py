"""Warn when a ledger is reopened under a different Python minor / pandas major."""
from __future__ import annotations

import shutil
import sqlite3
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import ledger as ledger_mod
from honestsweep import study as study_mod
from honestsweep.cli import main

FIX = Path(__file__).parent / "fixtures" / "ledger_0_1_0"


def _data():
    rng = np.random.default_rng(0)
    return pd.DataFrame({"r": rng.normal(0.001, 0.01, 120)}, index=pd.bdate_range("2020-01-01", periods=120))


def strat(d, k=1):
    return d["r"] * k


@pytest.fixture(autouse=True)
def _fresh_warned():
    study_mod._WARNED.clear()


def _run(root, grid=None):
    s = hs.Study("s", data=_data(), root=root)
    s.strategy(strat)
    s.run(grid or {"k": [1, 2, 3]}, n_jobs=1, progress=False)
    return s


def _set(root, key, value):
    con = sqlite3.connect(root / "ledger.sqlite")
    with con:
        con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))
    con.close()


def test_first_run_records_environment(tmp_path):
    s = _run(tmp_path / "s")
    for k, v in ledger_mod.current_env().items():
        assert s.ledger.get_meta(k) == v
    assert s.ledger.get_meta("env_python") == f"{sys.version_info.major}.{sys.version_info.minor}"
    assert s.ledger.get_meta("env_honestsweep") == hs.__version__
    assert s.ledger.env_warning() is None


def test_recorded_once_never_overwritten(tmp_path):
    root = tmp_path / "s"
    _run(root)
    _set(root, "env_python", "3.9")
    with pytest.warns(UserWarning):
        s = _run(root, {"k": [4]})
    assert s.ledger.get_meta("env_python") == "3.9"


def test_same_environment_is_silent(tmp_path):
    root = tmp_path / "s"
    _run(root)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = hs.Study("s", data=_data(), root=root)
        s.strategy(strat)
        assert not any("different environment" in f for f in s.honest().flags)


def test_python_mismatch_warns_once_and_flags(tmp_path):
    root = tmp_path / "s"
    _run(root)
    _set(root, "env_python", "3.9")
    with pytest.warns(UserWarning, match=r"Python 3\.9 -> 3\.\d+.*cache_key.*N can inflate"):
        hs.Study("s", data=_data(), root=root)
    with warnings.catch_warnings():  # one-time: a second open in the same process is silent
        warnings.simplefilter("error")
        s2 = hs.Study("s", data=_data(), root=root)
    s2.strategy(strat)
    h = s2.honest()
    assert any("different environment" in f and "Python 3.9" in f for f in h.flags)


def test_pandas_major_mismatch(tmp_path):
    root = tmp_path / "s"
    _run(root)
    _set(root, "env_pandas", "0")  # never a real major, so it differs on every pandas
    with pytest.warns(UserWarning, match=r"pandas 0 -> "):
        hs.Study("s", data=_data(), root=root)


def test_numpy_and_honestsweep_difference_do_not_warn(tmp_path):
    root = tmp_path / "s"
    _run(root)
    _set(root, "env_numpy", "1")
    _set(root, "env_honestsweep", "0.0.1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = hs.Study("s", data=_data(), root=root)
    assert s.ledger.env_warning() is None


def test_run_under_mismatch_logs_event(tmp_path):
    root = tmp_path / "s"
    _run(root)
    _set(root, "env_python", "3.9")
    with pytest.warns(UserWarning):
        s = _run(root, {"k": [7]})
    msgs = [r[0] for r in s.ledger.con.execute("SELECT message FROM events")]
    assert any("different environment" in m for m in msgs)


def test_cli_show_and_report_surface_it(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    _run(tmp_path / "s")
    _set(tmp_path / "s", "env_python", "3.9")
    with pytest.warns(UserWarning):
        assert main(["show", "s"]) == 0
    assert "warning: this ledger was written under a different environment" in capsys.readouterr().out
    study_mod._WARNED.clear()
    out = tmp_path / "r.html"
    with pytest.warns(UserWarning):
        assert main(["report", "s", "-o", str(out)]) == 0
    assert "different environment" in out.read_text(encoding="utf-8")


def test_reset_clears_baseline(tmp_path):
    s = _run(tmp_path / "s")
    s.reset(confirm=True)
    assert s.ledger.get_meta("env_python") is None
    s.ledger.record_env()  # now empty: a fresh baseline is recorded
    assert s.ledger.get_meta("env_python") == ledger_mod.current_env()["env_python"]


def test_no_baseline_recorded_for_existing_history(tmp_path):
    s = _run(tmp_path / "s")
    s.ledger.forget_env()
    s.ledger.record_env()  # trials exist: their environment is unknown, so nothing is recorded
    assert s.ledger.get_meta("env_python") is None


def test_legacy_0_1_0_ledger_does_not_warn_and_stays_unrecorded(tmp_path, monkeypatch):
    home = tmp_path / "home"
    shutil.copytree(FIX / "legacy", home / "legacy")
    monkeypatch.setenv("HONESTSWEEP_HOME", str(home))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = hs.Study.open("legacy")
        assert len(s.trials()) > 0
        assert main(["show", "legacy"]) == 0
    assert s.ledger.get_meta("env_python") is None
    assert s.ledger.env_warning() is None
    s.ledger.record_env()
    assert s.ledger.get_meta("env_python") is None


def test_read_only_ledger_is_never_written(tmp_path):
    s = hs.Study("s", data=_data(), root=tmp_path / "s")  # new ledger, no trials, no baseline
    s.ledger.readonly = True  # what Ledger sets on read-only storage (fix/ledger-robustness)
    s.ledger.record_env()
    assert s.ledger.get_meta("env_python") is None
    s.ledger.readonly = False
    s.ledger.record_env()
    assert s.ledger.get_meta("env_python") is not None
