"""One Diagnostic record and one channel: codes, severities, warnings, dedupe, derived flags."""
from __future__ import annotations

import json
import warnings

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import diagnostics as dg
from honestsweep.cli import main
from honestsweep.diagnostics import CODES, Channel, Diagnostic


def _data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"r": rng.normal(0.001, 0.01, n)}, index=pd.bdate_range("2018-01-01", periods=n))


def strat(d, k=1):
    return d["r"] * k


@pytest.fixture(autouse=True)
def _fresh():
    dg.reset_seen()


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    return tmp_path


def _run(data, name="w"):
    s = hs.Study(name, data=data)
    s.strategy(strat)
    return s.run({"k": [1, 2, 3]}, n_jobs=1, progress=False)


BUILDERS = {
    "env.mismatch": lambda: dg.env_mismatch(["Python 3.9 -> 3.13"]),
    "identity.capture_drift": lambda: dg.capture_drift(["_slow.cache"], ["_slow.cache"]),
    "keys.invalid_skipped": lambda: dg.invalid_keys(2, ["'a'", "'b'"]),
    "windows.multi": lambda: dg.data_windows(2, 3),
    "autocorr.high": lambda: dg.autocorr_high(0.5, 3.0, 2.0),
    "stats.undefined": dg.stats_undefined,
    "dsr.below_threshold": lambda: dg.dsr_below_threshold(0.4, 50, 0.95),
    "dsr.effective_diagnostic": lambda: dg.dsr_effective_diagnostic(0.97),
    "pbo.high": lambda: dg.pbo_high(0.7, 0.5),
    "n.few_trials": lambda: dg.few_trials(5),
    "n.external": lambda: dg.external_trials(7),
    "store.network_fs": lambda: dg.network_fs("nfs4", "/mnt/x"),
    "run.pool_overhead": lambda: dg.pool_overhead(4, 3e-4, 0.98, 0.24, 200),
    "identity.uncaptured_global": lambda: dg.uncaptured_globals(["CFG", "WEIGHTS"]),
    "robust.spike": lambda: dg.robust_spike(0.3, 0.6, 4, 0.5, 0.8),
    "robust.edge": lambda: dg.robust_edge(["lookback"]),
    "robust.thin": lambda: dg.robust_thin(1, 4),
    "robust.adaptive": lambda: dg.robust_adaptive(5, 20, "requested"),
    "robust.scope": lambda: dg.robust_scope(1, 5),
    "robust.not_applicable": lambda: dg.robust_not_applicable("no ordered parameter"),
    "suggest.sweep_not_surviving": lambda: dg.suggest_sweep_not_surviving("likely_overfit", 240),
    "suggest.is_edge": lambda: dg.suggest_is_edge(["lookback"]),
    "suggest.low_coverage": lambda: dg.suggest_low_coverage(0, "no smoothing was possible"),
}


def test_every_code_has_exactly_one_builder_with_the_cataloged_severity():
    assert set(BUILDERS) == set(CODES)
    for code, build in BUILDERS.items():
        d = build()
        assert d.code == code and d.severity == CODES[code][0] and d.message
        assert d.severity in ("info", "caution", "warning")
        assert json.dumps(d.to_dict())  # JSON-ready
        assert str(d) == d.message


def test_builders_without_a_condition_return_none():
    assert dg.env_mismatch([]) is None
    assert dg.data_windows(1, 0) is None


def test_channel_warns_only_for_warning_severity():
    ch = Channel()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ch.emit(BUILDERS["autocorr.high"]())
        ch.emit(BUILDERS["n.external"]())
        ch.emit(None)
        ch.collect(BUILDERS["env.mismatch"]())  # collect never warns
    assert ch.codes() == ["autocorr.high", "n.external", "env.mismatch"]
    assert len(ch) == 3
    with pytest.warns(UserWarning, match="different data hashes"):
        ch.emit(BUILDERS["windows.multi"]())


def test_once_set_dedupes_by_scope_and_text_and_warning_points_at_the_caller():
    seen: set = set()
    ch = Channel()
    with pytest.warns(UserWarning) as rec:
        ch.emit(BUILDERS["windows.multi"](), once=seen, stacklevel=1)
    assert rec[0].filename == __file__  # stacklevel counts from the function that calls emit
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ch.emit(BUILDERS["windows.multi"](), once=seen)  # same scope and text: silent
    with pytest.warns(UserWarning):
        ch.emit(BUILDERS["windows.multi"](), once=seen, scope="other-study")
    with pytest.warns(UserWarning):
        ch.emit(dg.data_windows(3, 3), once=seen)  # different text
    assert len(ch) == 4  # deduped warnings are still collected


def test_render_warning_adds_context_and_hint_render_cli_prefixes_warnings():
    d = BUILDERS["env.mismatch"]()
    text = dg.render_warning(d, "study 's': ")
    assert text.startswith("study 's': this ledger") and "troubleshooting.md" in text
    assert dg.render_warning(BUILDERS["windows.multi"]()) == BUILDERS["windows.multi"]().message
    assert dg.render_cli(d) == "warning: " + d.message
    c = BUILDERS["autocorr.high"]()
    assert dg.render_cli(c) == c.message


def test_honest_diagnostics_and_derived_flags(home):
    h = _run(_data()).honest()
    assert all(isinstance(d, Diagnostic) for d in h.diagnostics)
    assert h.flags == [d.message for d in h.diagnostics]
    assert "n.few_trials" in [d.code for d in h.diagnostics]
    assert {d.code for d in h.diagnostics} <= set(CODES)
    j = h.to_dict()
    assert j["flags"] == h.flags and j["diagnostics"][0]["code"] == h.diagnostics[0].code
    assert json.dumps(j)


def test_flags_is_not_a_constructor_field():
    assert "flags" not in {f.name for f in __import__("dataclasses").fields(hs.results.Honest)}


def test_data_window_warning_is_once_per_study_object(home):
    _run(_data().iloc[:200])
    s = hs.Study("w", data=_data().iloc[200:])
    s.strategy(strat)
    s.run({"k": [1, 2, 3]}, n_jobs=1, progress=False)
    with pytest.warns(UserWarning, match="data hashes") as rec:
        s.results().honest()
    assert len([w for w in rec if "data hashes" in str(w.message)]) == 1
    with warnings.catch_warnings():  # a fresh Results of the same Study: already told
        warnings.simplefilter("error")
        h = s.results().honest()
    assert "windows.multi" in [d.code for d in h.diagnostics]  # still a diagnostic every time
    s2 = hs.Study.open("w", data=_data().iloc[200:])  # a new Study object warns again
    s2.strategy(strat)
    with pytest.warns(UserWarning, match="data hashes"):
        s2.results().honest()


def test_one_message_per_condition_across_flags_warning_and_cli(home, capsys):
    _run(_data().iloc[:200])
    res = _run(_data().iloc[200:])
    with pytest.warns(UserWarning) as rec:
        h = res.honest()
    d = next(d for d in h.diagnostics if d.code == "windows.multi")
    assert [str(w.message) for w in rec if "data hashes" in str(w.message)] == [d.message]
    assert main(["show", "w"]) == 0
    assert "warning: " + d.message in capsys.readouterr().out
