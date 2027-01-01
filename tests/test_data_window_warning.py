"""Same (code_hash, params) on several data hashes: N does not grow, but we warn."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.cli import main
from honestsweep.results import data_window_stats


def strat(data, k):
    return data["ret"].rolling(k).mean().shift(1).fillna(0)


@pytest.fixture
def data(make_data):
    return make_data(400, 1)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))


def _run(data, name="w"):
    s = hs.Study(name, data=data)
    s.strategy(strat)
    return s.run({"k": [3, 5, 8]}, n_jobs=1, progress=False)


def test_single_window_no_warning(home, data):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        h = _run(data).honest()
    assert (h.n_data_windows, h.n_trials_multi_window) == (1, 0)
    assert not any("data hashes" in f for f in h.flags)


def test_two_windows_warn_and_n_unchanged(home, data):
    _run(data.iloc[:200])
    res = _run(data.iloc[200:])
    with pytest.warns(UserWarning, match="does not grow with data windows"):
        h = res.honest()
    assert h.n_trials_raw == 3  # N is not changed
    assert (h.n_data_windows, h.n_trials_multi_window) == (2, 3)
    assert any("data hashes" in f for f in h.flags)
    with warnings.catch_warnings():  # cached: no second warning from the same Results
        warnings.simplefilter("error")
        res.honest()
    assert h.to_dict()["n_data_windows"] == 2


def test_partial_overlap_counts_only_repeated_pairs(home, data):
    _run(data.iloc[:200])
    s = hs.Study("w", data=data.iloc[200:])
    s.strategy(strat)
    res = s.run({"k": [3, 5, 8, 13]}, n_jobs=1, progress=False)
    with pytest.warns(UserWarning):
        h = res.honest()
    assert h.n_trials_raw == 4 and h.n_trials_multi_window == 3


def test_stats_helper_empty():
    assert data_window_stats(pd.DataFrame(columns=["code_hash", "params", "data_hash"])) == (1, 0)


def test_report_and_cli(home, data, tmp_path, capsys):
    _run(data.iloc[:200])
    res = _run(data.iloc[200:])
    with pytest.warns(UserWarning):
        html = res.report(str(tmp_path / "r.html"))
    text = Path(html).read_text(encoding="utf-8")
    assert "Data windows (N does not grow with them)" in text
    assert main(["show", "w"]) == 0
    out = capsys.readouterr().out
    assert "warning:" in out and "3 distinct trials" in out
    with pytest.warns(UserWarning):
        assert main(["show", "w", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["n_trials_multi_window"] == 3 and j["n_trials_raw"] == 3


def _window_warning_site(call):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        call()
    (w,) = [w for w in rec if "data windows" in str(w.message)]
    return w.filename, w.lineno


def test_window_warning_points_at_the_callers_line(home, data):
    _run(data.iloc[:200])
    res = _run(data.iloc[200:])
    here = Path(__file__).resolve()

    def via_results():
        res.honest()  # CALLSITE-RESULTS

    fn, line = _window_warning_site(via_results)
    assert Path(fn).resolve() == here
    assert "CALLSITE-RESULTS" in here.read_text().splitlines()[line - 1]

    s = hs.Study("w", data=data.iloc[200:])
    s.strategy(strat)

    def via_study():
        s.honest()  # CALLSITE-STUDY

    fn, line = _window_warning_site(via_study)
    assert Path(fn).resolve() == here
    assert "CALLSITE-STUDY" in here.read_text().splitlines()[line - 1]

    res2 = _run(data.iloc[200:], name="w2")
    _run(data.iloc[:200], name="w2")  # same study name, other window: evidence() path
    fn, line = _window_warning_site(lambda: res2.evidence())  # CALLSITE-EVIDENCE
    assert Path(fn).resolve() == here
