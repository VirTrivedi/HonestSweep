"""Report assembly: one small function per section, and the two page writers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..analysis import autocorr_message
from ..analysis.origin import derive_origin, n_adaptive
from ..errors import AnalysisError
from . import charts, robust
from .adapter import HeadlineView, VerdictView, headline_view, num, verdict_view
from .analysis import ReportData, collect
from .constants import DEFAULT_PAGE_SIZE, MAX_FAIL_ROWS
from .panels import effective_n_summary, mintrl_summary, panel_html, summary_rows
from .render import esc, kv_table, load_text, render
from .tables import paged_table, trial_rows

TRIAL_COLUMNS = [
    "trial_id",
    "params",
    "status",
    "n_obs",
    "sharpe_annualized",
    "skew",
    "kurtosis",
    "code_hash",
    "duration",
    "error",
]
FAILURE_COLUMNS = ["trial_id", "params", "status", "code_hash", "error"]


HEATMAP_CAPTION = (
    '<p class="muted">Each cell is the maximum annualized Sharpe over all trials that share it '
    "(a maximum projection, not a slice through the best configuration), so it is the more optimistic "
    "picture.</p>"
)


def _section(title: str, body: str) -> str:
    return f"<h2>{esc(title)}</h2>{body}"


def subtitle(version: str, trials: pd.DataFrame, origin: pd.Series | None = None) -> str:
    text = (
        f"honestsweep {version} · {trials['code_hash'].nunique()} code version(s) seen · "
        f"{len(trials)} trials on current data"
    )
    if origin is not None:
        cur = origin[origin.index.isin(trials["cache_key"])]
        n_opt, n_prop = int((cur == "optuna").sum()), int((cur == "proposed").sum())
        if n_opt + n_prop:
            parts = [f"{n} {name}" for n, name in ((n_opt, "optuna"), (n_prop, "proposed")) if n]
            text += f" · {n_opt + n_prop} of {len(cur)} configurations chosen adaptively ({', '.join(parts)})"
    return text


def trial_origin(res) -> pd.Series | None:
    """Origin label per configuration when any is adaptive on the current data, else None (the
    report then stays exactly as in 0.4)."""
    snap = res.snapshot()
    origin = derive_origin(snap.all_trials, res.study.ledger.proposals())
    cur = origin[origin.index.isin(snap.trials["cache_key"])]
    return origin if n_adaptive(cur) else None


def verdict_section(v: VerdictView) -> str:
    return f'<div class="verdict {v.style}">{esc(v.text)}</div>'


def caution_section(v: VerdictView, head: HeadlineView) -> str:
    if not v.autocorr_warning:
        return ""
    msg = autocorr_message(head.best_autocorr_lag1, head.best_autocorr_vif)
    return f'<div class="verdict warn">{esc(msg)}</div>'


def summary_section(head: HeadlineView, data: ReportData) -> str:
    return kv_table(summary_rows(head, data.ppy, data.external_reasons))


def diagnostics_section(v: VerdictView, notes: list[str]) -> str:
    """Bullet list of the analysis diagnostics followed by the report's own truncation notes."""
    return "".join(f'<p class="muted">• {esc(x)}</p>' for x in [*v.notes, *notes])


def evidence_sections(
    head: HeadlineView, data: ReportData, figs: charts.Figures
) -> list[tuple[str, str]]:
    """Search curve, Sharpe distribution and the CSCV pair as (title, figure html)."""
    out = [
        ("Search-aware curve", charts.search_curve(data, figs)),
        ("Distribution of trial Sharpes", charts.sharpe_distribution(data, head, figs)),
    ]
    if data.cscv is not None:
        out.append(charts.cscv_logits(data, figs))
        out.append(("Performance degradation", charts.cscv_degradation(data, figs)))
    return out


def heatmap_sections(
    data: ReportData, figs: charts.Figures
) -> tuple[list[tuple[str, str]], list[str]]:
    """Cluster (k x k) and capped trial-level correlation, then the parameter heatmap.
    Returns the sections and the truncation notes."""
    out: list[tuple[str, str]] = []
    notes: list[str | None] = []
    if data.clusters is not None:
        title, body, note = charts.cluster_heatmap(data, figs)
        out.append((title, body))
        notes.append(note)
        title, body, note = charts.trial_correlation(data, figs)
        out.append((title, body))
        notes.append(note)
    body_or_none, note = charts.param_heatmap(data, figs)
    if body_or_none:
        out.append(("Parameter heatmap (annualized Sharpe)", body_or_none + HEATMAP_CAPTION))
    notes.append(note)
    return out, [n for n in notes if n]


def equity_section(data: ReportData, figs: charts.Figures) -> tuple[str, str]:
    return "Equity curve of best configuration", charts.equity_curve(data, figs)


def panel_sections(head: HeadlineView, data: ReportData, figs: charts.Figures) -> str:
    """Effective N and MinTRL panels."""
    en_rows, en_note = effective_n_summary(head)
    en = panel_html(
        "Effective N vs N",
        en_rows,
        en_note,
        "warn" if num(head.n_trials_effective) is None else "info",
        charts.effective_n_bars(head, figs),
    )
    mt_rows, mt_note, mt_cls = mintrl_summary(head, data.best_n_obs, data.ppy)
    mt_v = num(head.mintrl_periods)
    chart = (
        charts.mintrl_bars(data.best_n_obs, mt_v, figs)
        if mt_v is not None and np.isfinite(mt_v) and data.best_n_obs is not None
        else ""
    )
    return en + panel_html("MinTRL vs observed sample length", mt_rows, mt_note, mt_cls, chart)


def trial_table_section(data: ReportData, page_size: int, origin: pd.Series | None = None) -> str:
    trials, cols = data.trials, TRIAL_COLUMNS
    if origin is not None:  # only when some trial was chosen adaptively: other reports are unchanged
        trials = trials.assign(origin=trials["cache_key"].map(origin).fillna("grid"))
        cols = [*TRIAL_COLUMNS, "origin"]
    return paged_table(trial_rows(trials, cols), cols, page_size)


def write_report(res, path: str, *, version: str, page_size: int = DEFAULT_PAGE_SIZE) -> str:
    if res.ok().empty:
        return write_failure_report(res, path, version=version, page_size=page_size)
    h = res.honest()
    head, verdict = headline_view(h), verdict_view(h)
    data = collect(res)
    figs = charts.Figures()
    heat, notes = heatmap_sections(data, figs)
    rob, rob_notes = robust.build(res, figs)
    notes = [*notes, *rob_notes]
    origin = trial_origin(res)
    sections = [*evidence_sections(head, data, figs), *heat, *rob, equity_section(data, figs)]
    body = "".join(_section(t, g) for t, g in sections) + panel_sections(head, data, figs)
    page = render(
        "page.tmpl",
        title=esc(data.name),
        css=load_text("report.css"),
        subtitle=esc(subtitle(version, data.trials, origin)),
        verdict=verdict_section(verdict),
        caution=caution_section(verdict, head),
        summary=summary_section(head, data),
        notes=diagnostics_section(verdict, notes),
        sections=body,
        table_heading="All trials",
        table=trial_table_section(data, page_size, origin),
        script=load_text("table.js"),
    )
    Path(path).write_text(page, encoding="utf-8")
    return str(Path(path).resolve())


def write_failure_report(
    res, path: str, *, version: str, page_size: int = DEFAULT_PAGE_SIZE
) -> str:
    """Report for a study in which no trial succeeded. honest() stays undefined (and raises);
    this page says so, shows N, and lists the failures. A study with no trials at all raises."""
    trials = res.trials
    if trials.empty:
        raise AnalysisError("no trials recorded for the current data; nothing to report")
    n_raw = res.n_trials()
    failed = trials[trials["status"] != "ok"]
    shown = failed.head(MAX_FAIL_ROWS)
    rows = trial_rows(shown, FAILURE_COLUMNS)
    more = (
        f"<p class='muted'>Showing the first {len(shown)} of {len(failed)} failed trials.</p>"
        if len(failed) > len(shown)
        else ""
    )
    kv = [
        ("Trials N (raw, ever run)", n_raw),
        ("Trials on current data", len(trials)),
        ("Failed", len(failed)),
        ("Successful", 0),
        ("Code versions seen", trials["code_hash"].nunique()),
        ("Periods per year", res.ppy),
    ]
    page = render(
        "failure.tmpl",
        title=esc(res.study.name),
        css=load_text("report.css"),
        subtitle=esc(subtitle(version, trials)),
        verdict=esc(
            f"No trial succeeded: all {len(failed)} trials failed, so no Sharpe, deflated "
            "Sharpe or overfitting statistics can be computed. "
            f"N = {n_raw} still counts every failed trial."
        ),
        summary=kv_table(kv),
        table=paged_table(rows, FAILURE_COLUMNS, page_size) + more,
        script=load_text("table.js"),
    )
    Path(path).write_text(page, encoding="utf-8")
    return str(Path(path).resolve())
