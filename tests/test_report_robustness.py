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
    return data["ret"].rolling(a).mean().dropna() * 2 + 0.003


def strat_ab(data, a, b):
    return data["ret"].rolling(a).mean().dropna() * b + 0.0003 * a


def strat_abc(data, a, b, c):
    return data["ret"].rolling(a).mean().dropna() * b + 0.00005 * c


def strat_acat(data, a, mode):
    return data["ret"].rolling(a).mean().dropna() * (1 if mode == "x" else 2) + 0.003


def strat_cat(data, mode):
    return data["ret"] * (1 if mode == "x" else 2) + 0.003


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


LITERALS = [
    # caveat
    "not a test and not evidence that the edge is real",
    "There is no p-value.",
    "its neighbours are never better than it",
    "neighbours that are independent of it look clearly worse even on a surface that is flat in truth",
    "a family of moving averages) a flat surface can show high retention and a high plateau score",
    "where they are independent a flat surface is usually flagged as a spike",
    "neither a flag nor its absence shows that a configuration is robust",
    "It does not change N, the verdict or any number elsewhere in this report.",
    # thresholds
    "robust.spike follows the conventions ROBUSTNESS_V1 (version 1)",
    "keeps less than 0.5 or the median neighbour keeps less than 0.8 of the best Sharpe",
    "These are conventions, not derived from data; the absence of the flag is not a certificate.",
    # forking
    ("The options below are a choice the library cannot count: trying several and keeping the flattering "
    "one is selection."),
    # slice note
    "with every other parameter held at the best configuration's value",
    "takes the maximum over the trials that share a cell, which is a more optimistic picture",
    # z
    ("It assumes iid returns, treats the best and its neighbour as a fixed pair (it ignores that the best "
    "was selected) and can be very large when neighbours share returns."),
    "It is shown for scale only and is not used by any diagnostic.",
    # chart titles are in plotly JSON
    "other parameters fixed at the best configuration's values",
]


def _norm(t):
    return " ".join(htmllib.unescape(t).split())


def test_section_wording_literals_in_rendered_html(grid2, tmp_path):
    sec = section(report_html(grid2, tmp_path))
    t = _norm(re.sub(r"<[^>]+>", " ", re.sub(r"<script.*?</script>", "", sec, flags=re.DOTALL)))
    for lit in LITERALS[:-1]:
        assert lit in t, lit
    assert LITERALS[-1].replace("'", "\\u0027") in sec or LITERALS[-1] in htmllib.unescape(sec)
    low = t.lower()
    for bad in ("validated", "proves", "confirms", "passes", "significant", "by selection alone"):
        assert bad not in low


def test_neighbour_grammar_and_fixed_note(tmp_path, data):
    s = mk(tmp_path, data, strat_a)
    run(s, {"a": list(range(2, 12))})
    t = text(section(report_html(s, tmp_path)))
    assert "neighbours run" not in t.replace("2 of 2 neighbours run", "") or "1 of 1 neighbour run" not in t
    assert "1 of 1 neighbours" not in t


def test_categorical_caption_literal_and_best_first(tmp_path, data):
    s = mk(tmp_path, data, strat_acat)
    run(s, {"a": list(range(2, 9)), "mode": ["x", "y"]})
    r = s.results().robustness()
    sec = section(report_html(s, tmp_path))
    assert "so levels are not a like-for-like comparison" in sec
    assert "with the other parameters chosen by argmax per level" in sec
    tbl, _ = robust.level_table(r)
    best = max(((k, v) for a in r.axes if a.level_best for k, v in a.level_best.items()), key=lambda kv: kv[1])
    assert tbl.index(f">{best[0]}<") < tbl.index(">" + next(k for a in r.axes if a.level_best
                                                       for k in a.level_best if k != best[0]) + "<")


def test_scatter_has_no_axis_table(tmp_path, data):
    import random
    rnd = random.Random(0)
    s = mk(tmp_path, data, strat_ab)
    run(s, [{"a": rnd.randint(2, 60), "b": round(rnd.uniform(1, 5), 3)} for _ in range(40)])
    r = s.results().robustness()
    if r.mode != "scatter":
        pytest.skip("sample was a lattice")
    sec = section(report_html(s, tmp_path))
    assert "not run" not in sec and "<th" not in sec and "there is no per-axis table" in sec


def neg_strat(data, a):
    return -data["ret"].abs() * (1 + a * 0.01) - 0.0005


def test_non_positive_best_sharpe_shows_only_a_note(tmp_path, data):
    s = mk(tmp_path, data, neg_strat)
    run(s, {"a": list(range(2, 12))})
    r = s.results().robustness()
    assert r.best_sharpe_ann is not None and r.best_sharpe_ann <= 0
    sec = section(report_html(s, tmp_path))
    assert sec is not None
    assert "retention is a share of the best Sharpe" in text(sec) and "robust.not_applicable" in sec
    assert "<table" not in sec and "plotly-graph-div" not in sec and "Plateau score" not in sec


def test_axis_table_escapes_cells():
    import dataclasses

    from honestsweep.analysis.robustness import AxisResult, NeighbourPoint
    pt = NeighbourPoint("k", "<b>1</b>", 1.0, 0.5, None)
    ax = AxisResult("a", "ordered", ("<b>1</b>", 2, 3), 1, pt, None, False, None, 2, 1)
    r = dataclasses.replace(_fake_r(), axes=(ax,))
    tbl, _ = robust.axis_table(r)
    assert "<b>1</b>" not in tbl and "&lt;b&gt;1&lt;/b&gt;" in tbl


def _fake_r():
    from honestsweep.analysis.robustness import Robustness
    return Robustness(mode="lattice", code_hash="c", best_cache_key="k", best_sharpe_ann=1.0, axes=(),
                      plateau_score=1.0, median_retention=1.0, worst_retention=1.0, n_slots=1, n_found=1,
                      radius=None, include_adaptive=False, thresholds_version=1, options={}, diagnostics=())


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


def _urls(html):
    return set(re.findall(r"https?://[^\s\"'<>)]+", html)), re.findall(r"<script[^>]*\ssrc=", html)


def test_section_adds_no_external_url_or_script(grid2, tmp_path, monkeypatch):
    with_section = report_html(grid2, tmp_path)
    monkeypatch.setattr(robust, "build", lambda res, figs: ([], []))
    without = report_html(grid2, tmp_path, "w.html")
    assert _urls(with_section) == _urls(without)
    assert "<link" not in with_section
    # plotly.js is inlined once: its bundle header occurs once per report, with or without the section
    assert with_section.count("plotly.js v") == without.count("plotly.js v") == 1
    assert with_section.count('class="plotly-graph-div"') == without.count('class="plotly-graph-div"') + 3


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
