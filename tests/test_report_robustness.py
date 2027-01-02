"""Report section "Parameter robustness" (0.5.0 P3): present and absent cases, wording, size caps,
origin-aware subtitle and the number freeze. The analysis itself is tested in test_robustness.py."""
from __future__ import annotations

import html as htmllib
import json
import re

import pytest

from honestsweep.report import build, robust
from tests.helpers.study import mk, run, run_opt

TITLE = "Parameter robustness (slice through the best configuration)"


def strat_a(data, a):
    return data["ret"].rolling(a).mean().dropna() * 2 + 0.0001


def strat_ab(data, a, b):
    return data["ret"].rolling(a).mean().dropna() * b + 0.0001 * a


def strat_abc(data, a, b, c):
    return data["ret"].rolling(a).mean().dropna() * b + 0.00005 * c


def strat_acat(data, a, mode):
    return data["ret"].rolling(a).mean().dropna() * (1 if mode == "x" else 2) + 0.0001


def strat_cat(data, mode):
    return data["ret"] * (1 if mode == "x" else 2) + 0.0001


def report_html(s, tmp_path, name="r.html"):
    p = tmp_path / name
    s.results().report(str(p))
    return p.read_text(encoding="utf-8")


def section(html):
    i = html.find("<h2>Parameter robustness")
    if i < 0:
        return None
    j = html.find("<h2>", i + 10)
    return html[i:j]


def text(sec):
    sec = re.sub(r"<script.*?</script>", "", sec, flags=re.DOTALL)
    return htmllib.unescape(re.sub(r"<[^>]+>", " ", sec))


@pytest.fixture
def grid2(tmp_path, data):
    s = mk(tmp_path, data, strat_ab)
    run(s, {"a": list(range(2, 9)), "b": [1, 2, 3, 4, 5]})
    return s


def test_section_present_for_lattice(grid2, tmp_path):
    html = report_html(grid2, tmp_path)
    sec = section(html)
    assert sec is not None and html.count("<h2>Parameter robustness") == 1
    t = text(sec)
    assert "Mode: lattice" in t and "Plateau score" in t and "neighbours run" in t
    assert "<table class='rob'" in sec and "<table class='t'>" not in sec
    # two ordered axes: two profiles and one slice
    assert sec.count("plotly-graph-div") == 3
    # after the parameter heatmap, before the equity curve
    assert html.index("Parameter heatmap") < html.index("<h2>Parameter robustness") < html.index("Equity curve")


def test_section_wording_is_plain_about_limits(grid2, tmp_path):
    t = text(section(report_html(grid2, tmp_path)))
    for claim in (robust.CAVEAT, robust.THRESHOLDS, robust.FORKING, robust.ZNOTE, robust.SLICE_NOTE):
        assert " ".join(claim.split()) in " ".join(t.split())
    low = t.lower()
    assert "no p-value" in low and "not a test" in low and "selection alone" in low
    assert "ROBUSTNESS_V1" in t and "not a certificate" in t
    for bad in ("validated", "proves", "confirms", "passes", "significant"):
        assert bad not in low


def test_threshold_text_quotes_the_named_constants():
    assert str(robust.ROBUSTNESS_V1.spike_worst) in robust.THRESHOLDS
    assert str(robust.ROBUSTNESS_V1.spike_median) in robust.THRESHOLDS


def test_old_heatmap_gets_the_max_projection_caption(grid2, tmp_path):
    html = report_html(grid2, tmp_path)
    assert build.HEATMAP_CAPTION in html
    assert html.count(build.HEATMAP_CAPTION) == 1
    assert "maximum projection" in build.HEATMAP_CAPTION


def test_no_caption_without_the_heatmap(tmp_path, data):
    s = mk(tmp_path, data, strat_abc)
    run(s, {"a": [2, 3, 4, 5], "b": [1, 2, 3], "c": [1, 2, 3]})
    html = report_html(s, tmp_path)
    assert build.HEATMAP_CAPTION not in html and "<h2>Parameter heatmap" not in html
    assert section(html) is not None


def test_absent_for_categorical_only(tmp_path, data):
    s = mk(tmp_path, data, strat_cat)
    run(s, {"mode": ["x", "y"]})
    assert section(report_html(s, tmp_path)) is None


def test_absent_for_too_few_trials(tmp_path, data):
    s = mk(tmp_path, data, strat_a)
    run(s, {"a": [2, 3, 4]})
    assert section(report_html(s, tmp_path)) is None


def test_absent_for_single_trial(tmp_path, data):
    s = mk(tmp_path, data, strat_a)
    run(s, {"a": [5]})
    assert section(report_html(s, tmp_path)) is None


def test_one_parameter_has_one_profile_and_no_slice(tmp_path, data):
    s = mk(tmp_path, data, strat_a)
    run(s, {"a": list(range(2, 20))})
    sec = section(report_html(s, tmp_path))
    assert sec is not None and sec.count("plotly-graph-div") == 1


def test_categorical_levels_table(tmp_path, data):
    s = mk(tmp_path, data, strat_acat)
    run(s, {"a": list(range(2, 9)), "mode": ["x", "y"]})
    sec = section(report_html(s, tmp_path))
    assert sec is not None and "Categorical parameters" in sec and "best Sharpe at level" in sec


def test_scatter_mode_says_so_and_has_no_profiles(tmp_path, data):
    import random
    rnd = random.Random(0)
    s = mk(tmp_path, data, strat_ab)
    grid = [{"a": rnd.randint(2, 60), "b": round(rnd.uniform(1, 5), 3)} for _ in range(40)]
    run(s, grid)
    r = s.results().robustness()
    html = report_html(s, tmp_path)
    sec = section(html)
    if r.mode == "scatter":
        assert "Scatter mode" in sec and sec.count("plotly-graph-div") == 0
    else:  # the sample happened to be a lattice: still a well-formed section
        assert sec is not None


def test_profile_cap_and_note_direct(grid2, tmp_path, monkeypatch):
    monkeypatch.setattr(robust, "MAX_ROBUST_PROFILES", 1)
    html = report_html(grid2, tmp_path)
    sec = section(html)
    assert sec.count("plotly-graph-div") == 2  # one profile + the slice
    assert "most sensitive of 2 ordered parameters" in html


def test_slice_cell_cap_omits_with_note(grid2, tmp_path, monkeypatch):
    monkeypatch.setattr(robust, "MAX_PARAM_HEATMAP_CELLS", 4)
    html = report_html(grid2, tmp_path)
    assert "Robustness slice omitted" in html
    assert section(html).count("plotly-graph-div") == 2


def test_axis_table_row_cap(grid2, tmp_path):
    r = grid2.results().robustness()
    tbl, note = robust.axis_table(r, max_rows=2)
    assert tbl.count("<tr>") == 3 and "first 2 of 4 rows" in note


def test_plotly_embedded_once_and_self_contained(grid2, tmp_path):
    html = report_html(grid2, tmp_path)
    assert html.count("Plotly.newPlot") == html.count("plotly-graph-div")
    assert "<script src=" not in html and "<link" not in html


def test_robustness_memoised_not_recomputed(grid2, tmp_path, monkeypatch):
    from honestsweep import results as R
    res = grid2.results()
    res.robustness()
    calls = []
    orig = R.compute_robustness
    monkeypatch.setattr(R, "compute_robustness", lambda *a, **k: calls.append(1) or orig(*a, **k))
    res.report(str(tmp_path / "x.html"))
    res.report(str(tmp_path / "y.html"))
    assert len(calls) == 2  # Results.robustness() is called, the snapshot memo answers each time


def test_number_freeze_honest_identical_with_and_without_section(grid2, tmp_path):
    before = json.dumps(grid2.results().honest().to_dict(), sort_keys=True)
    report_html(grid2, tmp_path)
    after = json.dumps(grid2.results().honest().to_dict(), sort_keys=True)
    assert before == after


def test_report_without_section_matches_zero_four_layout(tmp_path, data):
    """A study with no robustness section and no adaptive rows has the 0.4 subtitle and columns."""
    s = mk(tmp_path, data, strat_a)
    run(s, {"a": [2, 3]})
    html = report_html(s, tmp_path)
    assert "chosen adaptively" not in html and "<th>origin</th>" not in html


def test_optuna_rows_labelled_in_subtitle_and_table(tmp_path, data):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def space(trial):
        return {"a": trial.suggest_int("a", 2, 30)}

    s = mk(tmp_path, data, strat_a)
    run(s, {"a": [2, 6, 10, 14]})
    run_opt(s, space, sampler=optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0)), n_trials=12, progress=False)
    html = report_html(s, tmp_path)
    assert "configurations chosen adaptively" in html and "optuna" in html
    assert "<th>origin</th>" in html


def test_proposed_rows_counted_in_subtitle(tmp_path, data):
    s = mk(tmp_path, data, strat_a)
    run(s, {"a": [2, 3, 4, 5, 6, 7]})
    last = int(s.trials()["trial_id"].max())
    run(s, {"a": [20, 21]})
    keys = list(s.trials().sort_values("trial_id")["cache_key"].tail(2))
    s.ledger.add_proposal("refine", {"last_trial_id": last}, [{"cache_key": k, "params": {}, "reason": "t"} for k in keys])
    html = report_html(s, tmp_path)
    assert "2 of 8 configurations chosen adaptively (2 proposed)" in html


def test_adaptive_rows_excluded_by_default_in_section(tmp_path, data):
    optuna = pytest.importorskip("optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def space(trial):
        return {"a": trial.suggest_int("a", 2, 40)}

    s = mk(tmp_path, data, strat_a)
    run(s, {"a": list(range(2, 12))})
    run_opt(s, space, sampler=optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=1)), n_trials=15, progress=False)
    sec = section(report_html(s, tmp_path))
    assert sec is not None
    assert "include_adaptive=False" in sec


def test_user_text_is_escaped_in_the_section(tmp_path, data):
    s = mk(tmp_path, data, strat_acat)
    run(s, {"a": list(range(2, 9)), "mode": ["<i>x</i>", "y&z"]})
    sec = section(report_html(s, tmp_path))
    assert sec is not None
    assert "<i>x</i>" not in sec.replace("&lt;i&gt;x&lt;/i&gt;", "")
