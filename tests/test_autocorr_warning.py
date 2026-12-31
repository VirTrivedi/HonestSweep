"""Autocorrelation caution: informational only, never changes a verdict number."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep import cli
from honestsweep import stats as st

from .strategies import momentum


def _iid(seed, T=750):
    return pd.DataFrame({"ret": np.random.default_rng(seed).normal(0, 0.01, T)},
                        index=pd.bdate_range("2015-01-01", periods=T))


def iid_pnl(data, lookback, lag):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(lag)
    return (sig * r).iloc[lookback + lag:].dropna()


def test_vif_iid_near_one_and_ma_large():
    x = np.random.default_rng(0).normal(size=5000)
    assert 1.0 <= st.autocorr_vif(x) < 1.3
    assert abs(st.lag1_autocorr(x)) < 0.05
    ma = pd.Series(x).rolling(10).mean().dropna().to_numpy()
    assert st.autocorr_vif(ma) > 5 and st.lag1_autocorr(ma) > 0.8


def test_vif_edge_cases():
    assert np.isnan(st.autocorr_vif(np.ones(5)))            # too short
    assert st.autocorr_vif(np.ones(100)) == 1.0             # zero variance
    assert np.isnan(st.lag1_autocorr([1.0, 2.0]))
    assert np.isnan(st.lag1_autocorr(np.ones(10)))
    x = np.random.default_rng(1).normal(size=200)
    x[5] = np.nan
    assert np.isfinite(st.autocorr_vif(x))
    neg = np.tile([1.0, -1.0], 100) + np.random.default_rng(2).normal(0, .01, 200)
    assert st.autocorr_vif(neg) == 1.0                      # clipped at 1


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HONESTSWEEP_HOME", str(tmp_path))
    return tmp_path


def _run(tmp_path, fn, axes, seed=3):
    s = hs.Study("ac", data=_iid(seed), root=tmp_path)
    s.strategy(fn)
    return s, s.run(axes, n_jobs=1, progress=False)


def test_iid_returns_not_flagged(tmp_path):
    _, res = _run(tmp_path, iid_pnl, {"lookback": [5, 10, 20], "lag": [1, 2]})
    h = res.honest()
    assert h.autocorr_warning is False
    assert h.best_autocorr_vif < 2 and abs(h.best_autocorr_lag1) < 0.3
    assert not any("autocorrelated" in f for f in h.flags)


def test_smoothed_pnl_flagged_without_changing_verdict(tmp_path):
    _, res = _run(tmp_path, momentum, {"lookback": [5, 10, 20], "hold": [8, 10]})
    h = res.honest()
    assert h.autocorr_warning is True and h.best_autocorr_vif > 2 and h.best_autocorr_lag1 > 0.5
    assert any("autocorrelated" in f and "independent returns" in f for f in h.flags)
    # statistics and verdict are exactly what they would be without the warning
    assert "autocorrel" not in h.verdict
    best = res.best_returns()
    sr = st.sharpe(best)
    sk, ku = st.moments(best)
    assert h.dsr_raw_n == pytest.approx(st.dsr(sr, len(best), sk, ku, h.n_trials_raw, h.var_sharpe))
    # report and CLI show it
    html_text = Path(res.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "autocorrelated" in html_text and "variance inflation factor" in html_text
    assert html_text.index("autocorrelated") < html_text.index("<table class=\"kv\">")


def test_cli_show_prints_caution_only_when_flagged(home, capsys):
    s = hs.Study("smooth", data=_iid(5))
    s.strategy(momentum)
    s.run({"lookback": [5, 10], "hold": [8, 10]}, n_jobs=1, progress=False)
    assert cli.main(["show", "smooth"]) == 0
    assert "autocorrelated" in capsys.readouterr().out
    s2 = hs.Study("plain", data=_iid(5))
    s2.strategy(iid_pnl)
    s2.run({"lookback": [5, 10], "lag": [1, 2]}, n_jobs=1, progress=False)
    assert cli.main(["show", "plain"]) == 0
    assert "autocorrelated" not in capsys.readouterr().out


def test_flag_in_json_dict(tmp_path):
    _, res = _run(tmp_path, momentum, {"lookback": [5, 10], "hold": [8, 10]})
    d = res.honest().to_dict()
    assert {"best_autocorr_lag1", "best_autocorr_vif", "autocorr_warning"} <= d.keys()
