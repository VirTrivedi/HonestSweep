import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.report import effective_n_summary, mintrl_summary
from honestsweep.results import Honest
from tests import qa_fixtures as Q


def mk(tmp_path, data, fn, name="t"):
    s = hs.Study(name, data=data, root=tmp_path / name)
    s.strategy(fn)
    return s


def run(s, grid):
    return s.run(grid, n_jobs=1, progress=False)


def H(**kw):
    base = {"best_params": {}, "best_sharpe": 0.1, "best_sharpe_ann": 1.6, "n_trials_raw": 10,
            "n_trials_ok": 10, "n_trials_effective": 4.0, "n_trials_effective_simple": 5.0,
            "var_sharpe": 0.01, "psr": 0.9, "dsr_raw_n": 0.5, "dsr_effective_n": 0.6, "pbo": 0.2,
            "mintrl_periods": 200.0, "mintrl_years": 0.8, "verdict": "v"}
    base.update(kw)
    return Honest(**base)


def test_report_has_new_sections(tmp_path):
    r = run(mk(tmp_path, Q.make_data(), Q.good), {"a": [1, 2, 3, 4, 5, 6]})
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "Effective N vs N" in raw and "MinTRL vs observed sample length" in raw
    assert "correlation clustering" in raw
    assert "src=\"http" not in raw and "src='http" not in raw


def test_report_effective_n_unavailable_for_two_trials(tmp_path):
    r = run(mk(tmp_path, Q.make_data(), Q.good), {"a": [1, 2]})
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "not computed" in raw and "Method: none" in raw


def test_report_single_trial_has_panels(tmp_path):
    r = run(mk(tmp_path, Q.make_data(), Q.good), {"a": [1]})
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "Effective N vs N" in raw and "MinTRL vs observed sample length" in raw


def test_report_short_sample_says_so(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=40)
    rng = np.random.default_rng(1)
    data = pd.DataFrame({"ret": rng.normal(0.0003, 0.01, 40)}, index=idx)
    r = run(mk(tmp_path, data, Q.good), {"a": [1, 2, 3]})
    h = r.honest()
    assert h.mintrl_periods > 40
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "The sample is shorter than MinTRL" in raw


def test_report_mintrl_infinite_when_sharpe_negative(tmp_path):
    def neg(data, a):
        return data["ret"] - 0.05 - a * 1e-4

    r = run(mk(tmp_path, Q.make_data(), neg), {"a": [1, 2, 3]})
    assert math.isinf(r.honest().mintrl_periods)
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "MinTRL is infinite" in raw and "nan" not in raw.split("MinTRL (best")[1][:200]


def test_report_identical_trials_effective_n_one(tmp_path):
    def strat(data, a):
        return data["ret"] + 1e-4

    r = run(mk(tmp_path, Q.make_data(), strat), {"a": [1, 2, 3, 4]})
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "count as one" in raw


def test_report_all_constant_returns_writes_failure_page(tmp_path):
    # constant series have zero volatility, so every trial fails: report() writes the failures page
    r = run(mk(tmp_path, Q.make_data(), Q.ret_const), {"a": [1, 2, 3]})
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "No trial succeeded" in raw


def test_report_constant_trials_mixed_with_good(tmp_path):
    def mixed(data, a):
        return data["ret"] * 0 + 0.01 if a == 3 else data["ret"] * (1 + a) + a * 1e-4

    r = run(mk(tmp_path, Q.make_data(), mixed), {"a": [1, 2, 3, 4]})
    raw = Path(r.report(str(tmp_path / "r.html"))).read_text(encoding="utf-8")
    assert "Effective N vs N" in raw


@pytest.mark.parametrize("mt", [float("nan"), float("inf"), None, 1e9])
def test_mintrl_summary_non_finite(mt):
    rows, note, cls = mintrl_summary(H(mintrl_periods=mt), 300, 252)
    assert note and cls in {"good", "bad", "warn"}
    assert "nan" not in " ".join(b for _, b in rows)


def test_mintrl_summary_branches():
    assert mintrl_summary(H(mintrl_periods=400.0), 300, 252)[2] == "bad"
    assert "shorter than MinTRL" in mintrl_summary(H(mintrl_periods=400.0), 300, 252)[1]
    assert mintrl_summary(H(mintrl_periods=100.0), 300, 252)[2] == "good"
    assert mintrl_summary(H(mintrl_periods=float("nan")), 300, 252)[2] == "warn"
    assert mintrl_summary(H(mintrl_periods=100.0), None, 252)[2] == "warn"
    assert mintrl_summary(H(mintrl_periods=100.0), float("nan"), 252)[2] == "warn"


def test_effective_n_summary_variants():
    rows, note = effective_n_summary(H(n_trials_effective=None, n_trials_effective_simple=None))
    assert "not computed" in dict(rows)["Effective N (diagnostic; the verdict uses raw N)"] and "Method: none" in note
    rows, note = effective_n_summary(H(n_trials_effective=float("nan"), n_trials_effective_simple=float("nan")))
    assert "Method: none" in note
    rows, note = effective_n_summary(H(n_trials_effective=10.0, n_trials_ok=10))
    assert "barely reduced" in note and "clustering" in dict(rows)["Effective N (diagnostic; the verdict uses raw N)"]
    assert "can pass pure noise" in note
    assert any("simple fallback" in a for a, _ in rows)
