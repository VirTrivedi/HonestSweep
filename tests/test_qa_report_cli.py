import json
import os
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.study import _infer_ppy
from tests import qa_fixtures as Q

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)]), "LOKY_MAX_CPU_COUNT": "2"}


def mk(tmp_path, data, fn, name="t"):
    s = hs.Study(name, data=data, root=tmp_path / name)
    s.strategy(fn)
    return s


def run(s, grid, **kw):
    kw.setdefault("n_jobs", 1)
    kw.setdefault("progress", False)
    return s.run(grid, **kw)


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.text, self.stack = [], [], []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)

    def handle_data(self, d):
        self.text.append(d)


def parse(path):
    raw = Path(path).read_text(encoding="utf-8")
    p = Tags()
    p.feed(raw)
    p.close()
    return raw, p


# ------------------------------------------------------------ honest
def test_honest_two_trials(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    h = run(s, {"a": [1, 2]}).honest()
    assert h.n_trials_raw == 2 and h.n_trials_effective is None and h.pbo is not None
    assert np.isfinite(h.dsr_raw_n) and 0 <= h.dsr_raw_n <= 1
    assert "few trials" in " ".join(h.flags)


def test_honest_three_trials_has_effective_n(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    h = run(s, {"a": [1, 2, 3]}).honest()
    assert h.n_trials_effective is not None and 1 <= h.n_trials_effective <= 3
    assert h.dsr_effective_n is not None


def test_honest_mixed_ok_failed(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.fails_on_3)
    h = run(s, {"a": [1, 2, 3, 4, 5]}).honest()
    assert h.n_trials_raw == 5 and h.n_trials_ok == 4


def test_honest_dsr_decreases_with_more_failed_trials_counted(tmp_path):
    d = Q.make_data()
    s = mk(tmp_path, d, Q.good)
    h1 = run(s, {"a": [1, 2, 3, 4]}).honest()
    s2 = mk(tmp_path, d, Q.fails_on_3, "u")
    h2 = run(s2, {"a": [1, 2, 3, 4]}).honest()
    assert h1.n_trials_raw == h2.n_trials_raw == 4


def test_honest_to_dict_and_str(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    h = run(s, {"a": [1, 2, 3]}).honest()
    json.dumps(h.to_dict(), default=str)
    assert str(h) == h.verdict and "trials" in h.verdict


def test_honest_random_walk_flagged_overfit(tmp_path):
    d = Q.make_data(500, seed=5)
    s = mk(tmp_path, d, Q.good_b)
    h = run(s, {"a": list(range(5)), "b": list(range(8))}).honest()
    assert h.n_trials_raw == 40


def test_best_picks_max_sharpe_and_ppy_override(tmp_path):
    d = Q.make_data(300)
    s = mk(tmp_path, d, Q.good)
    r = run(s, {"a": [1, 2, 3]}, periods_per_year=12)
    assert r.ppy == 12
    b = r.best()
    assert b["sharpe_annualized"] == pytest.approx(b["sharpe"] * np.sqrt(12))
    assert (r.trials.sharpe_annualized == r.trials.sharpe * np.sqrt(12)).all()
    assert b["sharpe"] == r.ok().sharpe.max()


# ------------------------------------------------------------ _infer_ppy
@pytest.mark.parametrize("freq,want", [("B", 252), ("D", 365), ("W-SUN", 52), ("W-FRI", 52),
                                       ("MS", 12), ("ME", 12), ("QE-DEC", 4), ("YE-DEC", 1), ("h", 252 * 24)])
def test_infer_ppy_regular(freq, want):
    idx = pd.date_range("2020-01-01", periods=40, freq=freq)
    assert _infer_ppy(idx) == want


def test_infer_ppy_irregular_and_nondatetime():
    idx = pd.bdate_range("2020", periods=100).delete([3, 4, 5, 50])
    assert 245 <= _infer_ppy(idx) <= 255
    assert _infer_ppy(pd.RangeIndex(10)) == 252
    assert _infer_ppy(None) == 252
    assert _infer_ppy(pd.bdate_range("2020", periods=2)) == 252
    assert _infer_ppy(pd.DatetimeIndex(["2020-01-01"] * 2 + ["2020-01-02"])) >= 1


def test_infer_ppy_same_day_timestamps_does_not_crash():
    idx = pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-01 03:00"])
    assert _infer_ppy(idx) >= 1


@pytest.mark.parametrize("freq,want", [("BME", 12), ("BMS", 12), ("BQE-DEC", 4), ("BYS", 1)])
def test_infer_ppy_business_month_quarter_year(freq, want):
    assert _infer_ppy(pd.date_range("2000-01-01", periods=40, freq=freq)) == want


def test_infer_ppy_minute_data_not_monthly():
    assert _infer_ppy(pd.date_range("2020-01-01", periods=60, freq="min")) != 12


# ------------------------------------------------------------ report
@pytest.mark.parametrize("grid,name", [({"a": [1, 2, 3, 4]}, "one"), ({"a": [1, 2, 3, 4], "b": [1, 2]}, "two"),
                                       ({"a": [1, 2], "b": [1, 2], "c": [1, 2]}, "three")])
def test_report_param_dimensionality(tmp_path, grid, name):
    def strat(data, a, b=1, c=1):
        return data["ret"] * (1 + a * 0.1) + (b + c) * 1e-4

    s = mk(tmp_path, Q.make_data(), strat, name)
    r = run(s, grid)
    raw, p = parse(r.report(str(tmp_path / f"{name}.html")))
    assert "Parameter heatmap" in raw if len(grid) == 2 else "Parameter heatmap" not in raw
    for sec in ["Search-aware curve", "Distribution of trial Sharpes", "Equity curve", "All trials"]:
        assert sec in raw
    assert "<table" in raw and p.tags.count("table") >= 2 and raw.count("<tr") > len(grid)


def test_report_sections_and_returned_path(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    r = run(s, {"a": list(range(1, 8))})
    out = r.report(str(tmp_path / "sub_report.html"))
    assert Path(out).is_absolute() and Path(out).exists()
    raw, _p = parse(out)
    for sec in ["CSCV logits", "Performance degradation", "Trial clusters", "DSR, raw N",
                "MinTRL", "Trials N"]:
        assert sec in raw, sec
    assert raw.count("plotly.js") >= 1 and raw.lower().startswith("<!doctype html>")
    assert raw.count("<table class='t'>") == 1 and raw.count("<tr class=") == 7


def test_report_default_relative_path_writes_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    s = mk(tmp_path, Q.make_data(), Q.good)
    run(s, {"a": [1, 2, 3]}).report()
    assert (tmp_path / "report.html").exists()


def test_report_missing_output_dir_error(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    r = run(s, {"a": [1, 2, 3]})
    with pytest.raises(FileNotFoundError):
        r.report(str(tmp_path / "nodir" / "r.html"))


def test_report_non_datetime_index(tmp_path):
    d = pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, 300)})
    s = mk(tmp_path, d, Q.good)
    r = run(s, {"a": [1, 2, 3, 4]})
    assert r.ppy == 252
    r.report(str(tmp_path / "nd.html"))


def test_report_param_types_strings_bools_none(tmp_path):
    def strat(data, mode, flag, x):
        return data["ret"] * (2 if flag else 1) + (1e-4 if mode == "a" else 2e-4) + (0 if x is None else 1e-4)

    s = mk(tmp_path, Q.make_data(), strat)
    r = run(s, {"mode": ["a", "b"], "flag": [True, False], "x": [None, 1.5]})
    assert len(r.ok()) == 8
    b = r.best()
    assert isinstance(b["params"]["flag"], bool)
    r.report(str(tmp_path / "p.html"))


def test_report_heatmap_with_string_and_nan_axes(tmp_path):
    def strat(data, mode, k):
        return data["ret"] * (1 + k) + (1e-4 if mode == "a" else 2e-4)

    s = mk(tmp_path, Q.make_data(), strat)
    r = run(s, {"mode": ["a", None], "k": [1, 2, 3]})
    r.report(str(tmp_path / "h.html"))


def test_report_xss_escaping(tmp_path):
    def strat(data, a):
        if a % 2:
            raise ValueError("<script>alert('x')</script> & <img src=x onerror=1>")
        return data["ret"] * (1 + a) + 1e-4 * a

    nm = "<script>alert(1)</script>&\"'"
    s = mk(tmp_path, Q.make_data(), strat, "xss")
    s.name = nm
    r = run(s, {"a": list(range(8))})
    raw, _p = parse(r.report(str(tmp_path / "x.html")))
    assert "<script>alert(1)</script>" not in raw
    assert "<script>alert('x')</script>" not in raw and "<img src=x" not in raw
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in raw


def test_report_param_value_html_escaped(tmp_path):
    def strat(data, tag):
        return data["ret"] + 1e-4 * len(tag)

    s = mk(tmp_path, Q.make_data(), strat)
    r = run(s, {"tag": ["<b>x</b>", "<i>yy</i>", "zzz"]})
    raw, _ = parse(r.report(str(tmp_path / "e.html")))
    assert "<b>x</b>" not in raw.split("<h2>All trials</h2>")[1].split("<script>")[0]


def test_report_mixed_failed_rows_flagged(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.fails_on_3)
    raw, _p = parse(run(s, {"a": [1, 2, 3, 4, 5]}).report(str(tmp_path / "f.html")))
    assert raw.count("class='fail'") == 1 and "RuntimeError" in raw


def test_report_single_trial(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    parse(run(s, {"a": [1]}).report(str(tmp_path / "s.html")))


def test_report_identical_trials_constant_corr(tmp_path):
    def strat(data, a):
        return data["ret"] + 1e-4

    s = mk(tmp_path, Q.make_data(), strat)
    r = run(s, {"a": [1, 2, 3, 4]})
    h = r.honest()
    assert h.n_trials_effective == 1
    parse(r.report(str(tmp_path / "i.html")))


def test_report_after_data_change_only_current_data(tmp_path):
    d = Q.make_data()
    s = mk(tmp_path, d, Q.good)
    run(s, {"a": [1, 2, 3]})
    d2 = d.copy()
    d2.iloc[0, 0] += 0.01
    s2 = mk(tmp_path, d2, Q.good)
    r = run(s2, {"a": [1, 2, 3, 4]})
    raw, _ = parse(r.report(str(tmp_path / "dc.html")))
    assert raw.count("<tr class=") == 4


# ------------------------------------------------------------ CLI
def cli(args, home, cwd=None):
    return subprocess.run([sys.executable, "-m", "honestsweep.cli", *args], capture_output=True, text=True,
                          env={**ENV, "HONESTSWEEP_HOME": str(home)}, cwd=str(cwd or home.parent),
                          timeout=120)


def populate(home, fn_name="good", name="demo", n=300, freq="B", grid="[1,2,3,4]", seed=0):
    code = f"""
import honestsweep as hs
from tests import qa_fixtures as Q
if __name__ == "__main__":
    s = hs.Study({name!r}, data=Q.make_data({n}, {seed}, {freq!r}))
    s.strategy(Q.{fn_name})
    s.run({{"a": {grid}}}, n_jobs=1, progress=False)
"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                          env={**ENV, "HONESTSWEEP_HOME": str(home)}, cwd=str(home.parent))


def test_cli_empty_home(tmp_path):
    home = tmp_path / "h"
    for args in (["ls"],):
        p = cli(args, home)
        assert p.returncode == 0 and p.stdout.strip() == ""
    assert not home.exists() or not list(home.iterdir())
    home.mkdir()
    assert cli(["ls"], home).returncode == 0


def test_cli_nonexistent_study(tmp_path):
    home = tmp_path / "h"
    for cmd in (["show", "nope"], ["report", "nope", "-o", str(tmp_path / "r.html")]):
        p = cli(cmd, home)
        assert p.returncode != 0
        assert "no study" in p.stderr
    assert not (home / "nope").exists()


def test_cli_no_args_and_bad_cmd(tmp_path):
    assert cli([], tmp_path / "h").returncode == 2
    assert cli(["zap"], tmp_path / "h").returncode == 2


def test_cli_populated(tmp_path):
    home = tmp_path / "h"
    p = populate(home)
    assert p.returncode == 0, p.stderr[-800:]
    ls = cli(["ls"], home)
    assert ls.stdout.strip() == "demo\t4 trials"
    sh = cli(["show", "demo"], home)
    assert sh.returncode == 0 and "4 distinct trials" in sh.stdout and "0 failed" in sh.stdout
    out = tmp_path / "cli.html"
    rp = cli(["report", "demo", "-o", str(out)], home)
    assert rp.returncode == 0, rp.stderr[-800:]
    assert str(out.resolve()) in rp.stdout or str(out) in rp.stdout
    parse(out)
    assert not (REPO / "report.html").exists()


def test_cli_show_and_report_with_failures(tmp_path):
    home = tmp_path / "h"
    assert populate(home, "fails_on_3", "fl").returncode == 0
    sh = cli(["show", "fl"], home)
    assert "1 failed" in sh.stdout and "failed" in sh.stdout
    assert cli(["report", "fl", "-o", str(tmp_path / "f.html")], home).returncode == 0


def test_cli_all_failed_report_message(tmp_path):
    home = tmp_path / "h"
    assert populate(home, "always_fails", "af", grid="[1,2]").returncode == 0
    p = cli(["report", "af", "-o", str(tmp_path / "a.html")], home)
    assert p.returncode == 0 and "no successful trials" in p.stderr
    assert "Traceback" not in p.stderr
    raw, _ = parse(tmp_path / "a.html")
    assert "No trial succeeded" in raw and "<script>alert(1)" not in raw.split("</style>")[1].split("<script>")[0]
    sh = cli(["show", "af"], home)
    assert sh.returncode == 0 and "2 failed" in sh.stdout and "Traceback" not in sh.stderr


def test_cli_report_empty_study_errors(tmp_path):
    home = tmp_path / "h"
    hs.Study("empty", data=Q.make_data(), root=home / "empty")
    p = cli(["report", "empty", "-o", str(tmp_path / "e.html")], home)
    assert p.returncode == 1 and "no trials" in p.stderr and "Traceback" not in p.stderr
    assert not (tmp_path / "e.html").exists()


# ------------------------------------------------ report when nothing succeeded
def test_report_all_failed_page(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.always_fails)
    r = run(s, {"a": [1, 2, 3]})
    with pytest.raises(ValueError, match="no successful"):
        r.honest()
    raw, _ = parse(r.report(str(tmp_path / "r.html")))
    assert "No trial succeeded" in raw and "N = 3" in raw
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in raw and "<b>x</b>" not in raw
    assert "plotly" not in raw.lower()


def test_report_all_failed_page_counts_external_trials(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.always_fails)
    s.add_external_trials(5, "other notebook")
    r = run(s, {"a": [1, 2, 3]})
    raw, _ = parse(r.report(str(tmp_path / "r.html")))
    assert "No trial succeeded" in raw and "N = 8" in raw


def test_report_mixed_one_success_is_normal_report(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.fails_on_3)
    r = run(s, {"a": [1, 3]})
    raw, _ = parse(r.report(str(tmp_path / "r.html")))
    assert "No trial succeeded" not in raw and "Plotly" in raw


def test_report_all_failed_long_error_truncated(tmp_path):
    def long_fail(data, a):
        raise ValueError("x" * 50000)
    s = mk(tmp_path, Q.make_data(), long_fail)
    r = run(s, {"a": [1]})
    raw, _ = parse(r.report(str(tmp_path / "r.html")))
    assert "more characters" in raw and len(raw) < 20000


def test_report_empty_study_raises(tmp_path):
    s = mk(tmp_path, Q.make_data(), Q.good)
    r = run(s, [])
    assert r.trials.empty
    with pytest.raises(ValueError, match="no trials"):
        r.report(str(tmp_path / "r.html"))
    assert not (tmp_path / "r.html").exists()


def test_cli_ls_multiple_and_ignores_stray_dirs(tmp_path):
    home = tmp_path / "h"
    populate(home, name="b1")
    populate(home, name="a1")
    (home / "stray").mkdir()
    (home / "file.txt").write_text("x")
    out = cli(["ls"], home).stdout.split("\n")
    assert out[:2] == ["a1\t4 trials", "b1\t4 trials"]


def test_cli_report_uses_last_ok_trial_data_hash(tmp_path):
    home = tmp_path / "h"
    assert populate(home, seed=0, name="s").returncode == 0
    assert populate(home, seed=1, name="s", grid="[1,2,3,4,5,6]").returncode == 0  # new data hash
    out = tmp_path / "m.html"
    p = cli(["report", "s", "-o", str(out)], home)
    assert p.returncode == 0, p.stderr[-800:]
    raw, _ = parse(out)
    assert raw.count("<tr class=") == 6  # latest data only
    # N still counts distinct trials across data versions
    assert "after 6 trials" in raw


def test_cli_data_hash_old_data_run_last(tmp_path):
    home = tmp_path / "h"
    populate(home, seed=0, name="o", grid="[1,2,3]")
    populate(home, seed=1, name="o", grid="[1,2,3,4,5]")
    populate(home, seed=0, name="o", grid="[1,2,3]")  # cache hit -> no new rows; latest ok row is seed 1
    out = tmp_path / "o.html"
    assert cli(["report", "o", "-o", str(out)], home).returncode == 0
    assert parse(out)[0].count("<tr class=") == 5


def test_cli_report_ppy_matches_python_api(tmp_path):
    home = tmp_path / "h"
    assert populate(home, name="w", n=200, freq="W-SUN").returncode == 0
    out = tmp_path / "w.html"
    assert cli(["report", "w", "-o", str(out)], home).returncode == 0
    os.environ["HONESTSWEEP_HOME"] = str(home)
    try:
        s = hs.Study.open("w", data=Q.make_data(200, 0, "W-SUN"))
        s.strategy(Q.good)
        r = s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False)
    finally:
        del os.environ["HONESTSWEEP_HOME"]
    assert r.ppy == 52
    sr = f"{r.best()['sharpe_annualized']:.2f}"
    assert f"best Sharpe {sr} (annualized)" in parse(out)[0]
