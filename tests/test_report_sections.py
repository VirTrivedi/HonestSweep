"""Report structure: adapter styling, templates, caps and pagination (tests/test_qa_report_cli.py
and tests/test_report_neff_mintrl.py cover the page content)."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from honestsweep.report import adapter, build, render, write_report
from honestsweep.report.analysis import cluster_heatmap_data, collect, trial_sample
from honestsweep.report.constants import (
    DSR_THRESHOLD,
    MAX_HEATMAP_CLUSTERS,
    MAX_TRIAL_COLUMNS,
    PBO_THRESHOLD,
)
from honestsweep.report.tables import paged_table
from honestsweep.results import Honest
from tests import qa_fixtures as Q
from tests.helpers.study import mk, run


def H(**kw):
    base = {
        "best_params": {},
        "best_sharpe": 0.1,
        "best_sharpe_ann": 1.6,
        "n_trials_raw": 10,
        "n_trials_ok": 10,
        "n_trials_effective": 4.0,
        "n_trials_effective_simple": 5.0,
        "var_sharpe": 0.01,
        "psr": 0.9,
        "dsr_raw_n": 0.99,
        "dsr_effective_n": 0.6,
        "pbo": 0.2,
        "mintrl_periods": 200.0,
        "mintrl_years": 0.8,
        "verdict": "v",
    }
    base.update(kw)
    return Honest(**base)


# ---------------------------------------------------------------- adapter: style from numbers
@pytest.mark.parametrize(
    "dsr,pbo,want",
    [
        (0.99, 0.2, "good"),
        (DSR_THRESHOLD, PBO_THRESHOLD, "good"),
        (0.94, 0.2, "bad"),
        (0.99, 0.51, "bad"),
        (0.5, 0.9, "bad"),
        (0.99, None, "good"),
        (0.5, None, "bad"),
        (float("nan"), 0.2, "warn"),
        (float("inf"), 0.2, "warn"),
        (0.99, float("nan"), "warn"),
    ],
)
def test_verdict_style_from_numbers(dsr, pbo, want):
    assert adapter.verdict_style(dsr, pbo) == want


def test_verdict_style_ignores_verdict_text():
    # the text says "overfit" (and there are flags); the numbers say it survives
    h = H(verdict="likely overfit", dsr_raw_n=0.99, pbo=0.1)
    assert adapter.verdict_view(h).style == "good"
    assert adapter.verdict_view(H(verdict="survives deflation", dsr_raw_n=0.2)).style == "bad"


def test_survives_with_flags_is_not_styled_bad():
    # a 'survives' verdict carrying a few-trials / external-trials flag must not be red
    # ("backtest overfitting" contains "overfit"); undefined is warn, overfit is bad
    flags = ["only 5 trials: DSR has little to deflate", "3 external trials counted"]
    from honestsweep.diagnostics import Diagnostic

    diags = [Diagnostic("few_trials", "caution", f) for f in flags]
    ok = H(
        verdict="survives deflation (not evidence of backtest overfitting)",
        diagnostics=diags,
        dsr_raw_n=0.99,
        pbo=0.2,
    )
    assert adapter.verdict_view(ok).style == "good"
    assert (
        adapter.verdict_view(
            H(verdict="undefined", diagnostics=diags, dsr_raw_n=float("nan"))
        ).style
        == "warn"
    )
    assert (
        adapter.verdict_view(H(verdict="likely overfit", diagnostics=diags, dsr_raw_n=0.5)).style
        == "bad"
    )


def test_headline_view_reads_honest_fields():
    v = adapter.headline_view(H(n_trials_raw=7))
    assert v.n_trials_raw == 7 and v.dsr_raw_n == 0.99 and v.mintrl_periods == 200.0


# ---------------------------------------------------------------- templates
def test_templates_are_package_data_and_fill_strictly():
    for name in ("page.tmpl", "failure.tmpl", "report.css", "table.js"):
        assert render.load_text(name).strip()
    with pytest.raises(KeyError):
        render.render("page.tmpl", title="x")  # a missing placeholder is an error, not a hole
    out = render.render(
        "failure.tmpl",
        title="t",
        css="",
        subtitle="s",
        verdict="v",
        summary="",
        table="",
        script="",
    )
    assert "$" not in out and "<h1>t</h1>" in out


# ---------------------------------------------------------------- paged table
def _blocks(raw):
    return [
        json.loads(m)
        for m in re.findall(
            r'<script type="application/json" data-page="\d+">(.*?)</script>', raw, re.DOTALL
        )
    ]


def test_paged_table_pages_and_first_page_static():
    rows = [(i % 5 == 0, [str(i), f"p{i}"]) for i in range(25)]
    raw = paged_table(rows, ["a", "b"], page_size=10)
    pages = _blocks(raw)
    assert [len(p) for p in pages] == [10, 10, 5]
    assert pages[0][0] == [1, "0", "p0"]
    assert raw.count("<tr class=") == 10 and raw.count("<tr class='fail'>") == 2
    assert 'data-total="25"' in raw and 'data-page-size="10"' in raw


def test_paged_table_json_cannot_break_out_of_script():
    bad = "</script><script>alert(1)</script> & <!-- \u2028"
    raw = paged_table([(False, [bad])], ["a"], page_size=5)
    assert "</script><script>alert(1)" not in raw and "<!--" not in raw
    assert _blocks(raw)[0][0][1] == bad  # and it round-trips


@pytest.mark.parametrize("ps", [0, -1, True, 2.5, "10"])
def test_paged_table_rejects_bad_page_size(ps):
    with pytest.raises(ValueError, match="page_size"):
        paged_table([], ["a"], page_size=ps)


def test_paged_table_empty():
    raw = paged_table([], ["a"], page_size=3)
    assert 'data-total="0"' in raw and _blocks(raw) == []


# ---------------------------------------------------------------- caps on real analysis data
def _many(tmp_path, n, T=40, **kw):
    def strat(data, seed):
        rng = np.random.default_rng(seed)
        base = np.random.default_rng(seed % 7).normal(0, 0.01, len(data))
        return pd.Series(0.7 * base + 0.7 * rng.normal(0.0003, 0.01, len(data)), index=data.index)

    s = mk(tmp_path, Q.make_data(T), strat)
    return run(s, {"seed": list(range(n))}, **kw)


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    return _many(tmp_path_factory.mktemp("big"), 330)


def test_trial_level_view_capped_at_300_columns(big):
    data = collect(big)
    pos, note = trial_sample(data)
    assert len(pos) <= MAX_TRIAL_COLUMNS == 300 and len(set(pos)) == len(pos)
    assert "300 of 330" in note
    pos2, note2 = trial_sample(data, max_columns=1000)
    assert len(pos2) == 330 and note2 is None
    assert list(pos) == [p for p in data.clusters.order if p in set(pos)]  # cluster order kept


def test_cluster_heatmap_is_k_by_k_and_capped(big):
    data = collect(big)
    corr, names, note = cluster_heatmap_data(data)
    k = data.clusters.k
    assert corr.shape == (k, k) == (len(names), len(names)) and k <= MAX_HEATMAP_CLUSTERS
    assert note is None
    corr2, _names2, note2 = cluster_heatmap_data(data, max_clusters=2)
    assert corr2.shape == (2, 2) and "2 largest of" in note2


def test_report_over_300_trials_is_bounded_and_paginated(big, tmp_path):
    out = write_report(big, str(tmp_path / "r.html"), page_size=100)
    raw = Path(out).read_text(encoding="utf-8")
    assert "Trial correlation (300 of 330 trials)" in raw and "Trial clusters (" in raw
    pages = _blocks(raw)
    assert [len(p) for p in pages] == [100, 100, 100, 30]
    assert raw.count("<tr class=") == 100  # only the first page is in the markup
    assert "All trials" in raw and "evenly spaced in cluster order" in raw


def test_report_page_size_validated(big, tmp_path):
    with pytest.raises(ValueError, match="page_size"):
        write_report(big, str(tmp_path / "r.html"), page_size=0)


def test_small_study_has_full_trial_correlation_and_no_truncation_note(tmp_path):
    r = _many(tmp_path, 12)
    raw = Path(r.report(str(tmp_path / "s.html"))).read_text(encoding="utf-8")
    assert "Trial correlation (12 trials)" in raw and "evenly spaced" not in raw


def test_param_heatmap_cell_cap_noted(tmp_path, monkeypatch):
    from honestsweep.report import charts

    monkeypatch.setattr(charts, "MAX_PARAM_HEATMAP_CELLS", 4)

    def strat(data, a, b):
        return data["ret"] * (1 + a * 0.1) + b * 1e-4

    r = run(mk(tmp_path, Q.make_data(), strat), {"a": [1, 2, 3], "b": [1, 2, 3]})
    raw = Path(r.report(str(tmp_path / "p.html"))).read_text(encoding="utf-8")
    assert "Parameter heatmap omitted" in raw and "Parameter heatmap (annualized" not in raw


def test_verdict_banner_class_follows_numbers(tmp_path):
    r = _many(tmp_path, 12)
    h = r.honest()
    raw = Path(r.report(str(tmp_path / "v.html"))).read_text(encoding="utf-8")
    want = adapter.verdict_style(h.dsr_raw_n, h.pbo)
    assert f'<div class="verdict {want}">' in raw


def test_sections_are_individually_callable(tmp_path):
    r = _many(tmp_path, 12)
    h = r.honest()
    head, verdict, data = adapter.headline_view(h), adapter.verdict_view(h), collect(r)
    assert "Best configuration" in build.summary_section(head, data)
    assert build.verdict_section(verdict).startswith('<div class="verdict ')
    assert build.diagnostics_section(verdict, ["note"]).count("<p") == len(verdict.notes) + 1
    assert build.trial_table_section(data, 5).count("<tr class=") == 5
    assert "MinTRL vs observed" in build.panel_sections(head, data, build.charts.Figures())
    assert "\n" not in build.subtitle("9.9", data.trials) and "9.9" in build.subtitle(
        "9.9", data.trials
    )
