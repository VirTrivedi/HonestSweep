"""`honestsweep robustness STUDY [--json]` (0.5.0 P3): the JSON document's keys are stable API, it is
separate from `show --json`, and the exit codes follow the other commands."""
from __future__ import annotations

import json

import pytest

import honestsweep as hs
from tests import qa_fixtures as Q
from tests.helpers.cli import cli, in_home


def strat_ab(data, a, b):
    return data["ret"].rolling(a).mean().dropna() * b + 0.0003 * a


def strat_acat(data, a, mode):
    return data["ret"].rolling(a).mean().dropna() * (1 if mode == "x" else 2) + 0.003


def strat_neg(data, a):
    return -data["ret"].abs() * (1 + a * 0.01) - 0.0005


TOP_KEYS = {
    "mode", "code_hash", "best_cache_key", "best_sharpe_ann", "axes", "plateau_score", "median_retention",
    "worst_retention", "n_slots", "n_found", "radius", "include_adaptive", "thresholds_version", "thresholds",
    "options", "n_scoped", "n_adaptive_included", "n_adaptive_excluded", "best_is_overall_best",
    "n_off_lattice", "diagnostics",
}
AXIS_KEYS = {"name", "kind", "values", "best_index", "lo", "hi", "at_edge", "level_best", "n_slots", "n_found"}
POINT_KEYS = {"cache_key", "value", "sharpe_ann", "drop", "z"}


@pytest.fixture
def home(tmp_path):
    h = tmp_path / "h"
    with in_home(h, tmp_path), hs.Study("demo", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(strat_ab)
        s.run({"a": list(range(2, 9)), "b": [1, 2, 3, 4, 5]}, n_jobs=1, progress=False)
    return h


def test_json_schema_is_stable(home):
    p = cli(["robustness", "demo", "--json"], home)
    assert p.returncode == 0 and p.stderr == ""
    d = json.loads(p.stdout)
    assert set(d) == TOP_KEYS
    assert d["mode"] == "lattice" and d["include_adaptive"] is False and d["thresholds_version"] == 1
    assert d["options"] == {"neighbourhood": "axial", "include_adaptive": False, "scale": {}}
    assert [a["name"] for a in d["axes"]] == ["a", "b"]
    for a in d["axes"]:
        assert set(a) == AXIS_KEYS
        for side in ("lo", "hi"):
            if a[side] is not None:
                assert set(a[side]) == POINT_KEYS
    for dg in d["diagnostics"]:
        assert set(dg) == {"code", "severity", "message", "details"} and dg["code"].startswith("robust.")


def test_json_matches_the_library(home, tmp_path):
    want = None
    with in_home(home, tmp_path), hs.Study("demo", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(strat_ab)
        want = s.results().robustness().to_dict()
    got = json.loads(cli(["robustness", "demo", "--json"], home).stdout)
    assert got == json.loads(json.dumps(want))


def test_not_in_show_json(home):
    shown = json.loads(cli(["show", "demo", "--json"], home).stdout)
    assert not ({"plateau_score", "axes", "robust"} & set(shown))
    assert not any("robust" in k for k in shown)


def test_options_are_passed_and_recorded(home):
    d = json.loads(cli(["robustness", "demo", "--json", "--neighbourhood", "full", "--include-adaptive",
                        "--scale", "a=log", "--scale", "b=linear"], home).stdout)
    assert d["options"]["neighbourhood"] == "full" and d["options"]["include_adaptive"] is True
    assert d["options"]["scale"] == {"a": "log", "b": "linear"}


def test_text_output(home):
    p = cli(["robustness", "demo"], home)
    assert p.returncode == 0
    assert "parameter robustness (lattice mode" in p.stdout and "plateau_score" in p.stdout
    assert "not a test" in p.stdout
    assert "a below" in p.stdout or "a above" in p.stdout


@pytest.mark.parametrize("scale", ["a", "a=", "=log", "a=sqrt"])
def test_bad_scale_is_a_usage_error(home, scale):
    p = cli(["robustness", "demo", "--scale", scale], home)
    assert p.returncode == 2 and "--scale" in p.stderr and p.stdout == ""


def test_scale_errors(home):
    p = cli(["robustness", "demo", "--scale", "b=log", "--scale", "b=linear"], home)
    assert p.returncode == 2 and "more than once" in p.stderr and p.stdout == ""
    assert cli(["robustness", "demo", "--scale", "zzz=log"], home).returncode == 2


def test_scale_on_categorical_is_usage_error(tmp_path):
    h = tmp_path / "h"
    with in_home(h, tmp_path), hs.Study("cat", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(strat_acat)
        s.run({"a": list(range(2, 9)), "mode": ["x", "y"]}, n_jobs=1, progress=False)
    p = cli(["robustness", "cat", "--scale", "mode=log"], h)
    assert p.returncode == 2 and "categorical" in p.stderr and p.stdout == ""


def test_text_has_z_caveat(home):
    assert "can be very large when neighbours share returns" in cli(["robustness", "demo"], home).stdout


def test_non_positive_best_prints_only_the_diagnostic(tmp_path):
    h = tmp_path / "h"
    with in_home(h, tmp_path), hs.Study("neg", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(strat_neg)
        s.run({"a": list(range(2, 12))}, n_jobs=1, progress=False)
    p = cli(["robustness", "neg"], h)
    assert p.returncode == 0 and "robust.not_applicable" in p.stdout or "no parameter robustness" in p.stdout
    assert "drop" not in p.stdout and "plateau_score" not in p.stdout
    d = json.loads(cli(["robustness", "neg", "--json"], h).stdout)
    assert set(d) == TOP_KEYS


def test_bad_neighbourhood_is_an_argparse_error(home):
    assert cli(["robustness", "demo", "--neighbourhood", "wide"], home).returncode == 2


def test_unknown_study(home):
    p = cli(["robustness", "nope", "--json"], home)
    assert p.returncode != 0 and p.stdout == "" and p.stderr.startswith("honestsweep:")


def test_no_successful_trials_exits_1(tmp_path):
    h = tmp_path / "h"
    with in_home(h, tmp_path), hs.Study("bad", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(Q.fails_on_3)
        s.run({"a": [3]}, n_jobs=1, progress=False)
    p = cli(["robustness", "bad", "--json"], h)
    assert p.returncode == 1 and p.stdout == "" and "no successful trials" in p.stderr
    r = cli(["report", "bad", "-o", str(tmp_path / "f.html")], h)
    assert r.returncode == 0 and "Parameter robustness" not in (tmp_path / "f.html").read_text(encoding="utf-8")


def test_mode_none_is_still_a_document(tmp_path):
    h = tmp_path / "h"
    with in_home(h, tmp_path), hs.Study("one", data=Q.make_data(300, 0, "B")) as s:
        s.strategy(Q.good)
        s.run({"a": [1, 2]}, n_jobs=1, progress=False)
    p = cli(["robustness", "one", "--json"], h)
    d = json.loads(p.stdout)
    assert p.returncode == 0 and d["mode"] == "none" and d["plateau_score"] is None
    assert [x["code"] for x in d["diagnostics"]] == ["robust.not_applicable"]
    t = cli(["robustness", "one"], h)
    assert t.returncode == 0 and "none mode" in t.stdout and "no parameter robustness to report" in t.stdout


def test_read_only(home):
    before = cli(["export", "demo", "--format", "json"], home).stdout
    cli(["robustness", "demo", "--json"], home)
    assert cli(["export", "demo", "--format", "json"], home).stdout == before
