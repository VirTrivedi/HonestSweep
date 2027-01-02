"""The report's "Parameter robustness" section (design 0.5.0, 2.8).

Pure presentation over a ``Robustness`` the analysis layer already computed (memoised on the
Snapshot): nothing here recomputes an analysis, and nothing here enters ``Evidence`` or ``Honest``.
The wording is deliberately plain about what the numbers are not; every claim is listed in the PR
that introduced this file and in docs/interpreting.md.
"""
from __future__ import annotations

import math

import plotly.graph_objects as go

from ..analysis.robustness import ROBUSTNESS_V1, AxisResult, Robustness
from .charts import Figures, plotly_text
from .constants import (
    DEFAULT_PAGE_SIZE,
    MAX_PARAM_HEATMAP_CELLS,
    MAX_ROBUST_PROFILES,
    MAX_TICK_LABELS,
)
from .render import esc

TITLE = "Parameter robustness (slice through the best configuration)"

# The exact text of each new statistical claim in the report. Kept as constants so the tests and the
# PR body quote the same strings that are rendered.
CAVEAT = (
    "A description of the surface around the best configuration in this sample, not a test and not "
    "evidence that the edge is real. There is no p-value. The best is the maximum of N trials, so its "
    "neighbours are never better than it, and neighbours that are independent of it look clearly worse "
    "even on a surface that is flat in truth. Where neighbours share most of their returns (for example "
    "a family of moving averages) a flat surface can show high retention and a high plateau score, and "
    "where they are independent a flat surface is usually flagged as a spike: neither a flag nor its "
    "absence shows that a configuration is robust. It does not change N, the verdict or any number "
    "elsewhere in this report."
)
THRESHOLDS = (
    f"robust.spike follows the conventions ROBUSTNESS_V1 (version {ROBUSTNESS_V1.version}): it is raised "
    f"when the worst neighbour keeps less than {ROBUSTNESS_V1.spike_worst:g} or the median neighbour "
    f"keeps less than {ROBUSTNESS_V1.spike_median:g} of the best Sharpe. These are conventions, not "
    "derived from data; the absence of the flag is not a certificate."
)
FORKING = (
    "The options below are a choice the library cannot count: trying several and keeping the "
    "flattering one is selection."
)
SLICE_NOTE = (
    "Each profile and the slice show only trials that ran, with every other parameter held at the "
    "best configuration's value. The report's Parameter heatmap, where shown, takes the maximum over the "
    "trials that share a cell, which is a more optimistic picture."
)
ZNOTE = (
    "z is the drop over the standard error of the difference of two Sharpes on common dates. It assumes "
    "iid returns, treats the best and its neighbour as a fixed pair (it ignores that the best was "
    "selected) and can be very large when neighbours share returns. It is shown for scale only and is "
    "not used by any diagnostic."
)
NOT_APPLICABLE = (
    "No parameter robustness is reported: retention is a share of the best Sharpe, which is undefined "
    "when the best Sharpe is not positive, so no neighbour table or chart is shown."
)
SCATTER_NOTE = (
    "Scatter mode: the trials are not on a grid, so the neighbours are the nearest trials rather than "
    "one step along an axis, and there is no per-axis table, profile line or slice."
)
LEVEL_NOTE = (
    "Each level's Sharpe is the best of the trials at that level, with the other parameters chosen by "
    "argmax per level, so levels are not a like-for-like comparison."
)
FIXED = "other parameters fixed at the best configuration's values"


_TD = "border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left;"


def _fmt(x, nd: int = 2) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.{nd}f}"


def summary_line(r: Robustness) -> str:
    """One paragraph: the headline numbers and the diagnostics, as plain text."""
    parts = [
        f"Mode: {r.mode}.",
        f"Best configuration: annualized Sharpe {_fmt(r.best_sharpe_ann)} (in-sample, the maximum of the trials in scope).",
        (f"Plateau score {_fmt(r.plateau_score)} (median share of the best Sharpe kept by the neighbours; "
         "1 = neighbours do as well as the best, 0 = a lone spike)."),
        f"Worst neighbour keeps {_fmt(r.worst_retention)} of the best Sharpe.",
        f"{r.n_found} of {r.n_slots} {'neighbour' if r.n_slots == 1 else 'neighbours'} run.",
    ]
    return " ".join(parts)


def _diag_html(r: Robustness) -> str:
    return "".join(f'<p class="muted">• [{esc(d.severity)}] {esc(d.code)}: {esc(d.message)}</p>'
                   for d in r.diagnostics)


def _sensitivity(a: AxisResult) -> float:
    drops = [p.drop for p in (a.lo, a.hi) if p is not None and math.isfinite(p.drop)]
    return max(drops) if drops else float("-inf")


def _ordered(r: Robustness) -> list[AxisResult]:
    """Ordered axes, most sensitive (largest one-step drop) first; ties keep the analysis order."""
    axes = [a for a in r.axes if a.kind == "ordered"]
    return sorted(axes, key=lambda a: -_sensitivity(a))


def axis_table(r: Robustness, max_rows: int = DEFAULT_PAGE_SIZE) -> tuple[str, str | None]:
    """One row per ordered axis and side. Returns (html, note when rows were cut)."""
    rows = []
    for a in r.axes:
        if a.kind != "ordered":
            continue
        best = a.values[a.best_index] if 0 <= a.best_index < len(a.values) else ""
        last = len(a.values) - 1
        for side, p in (("below", a.lo), ("above", a.hi)):
            if p is None:
                edge = a.best_index == (0 if side == "below" else last)
                rows.append((a.name, str(best), side, "edge of grid" if edge else "not run", "", "", ""))
            else:
                rows.append((a.name, str(best), side, str(p.value), _fmt(p.sharpe_ann), _fmt(p.drop), _fmt(p.z)))
    if not rows:
        return "", None
    note = None
    if len(rows) > max_rows:
        note = f"Robustness axis table shows the first {max_rows} of {len(rows)} rows."
        rows = rows[:max_rows]
    head = ["parameter", "best value", "neighbour", "value", "Sharpe (ann.)", "drop", "z"]
    th = "".join(f"<th style='{_TD}background:#f5f5f5'>{esc(h)}</th>" for h in head)
    body = ""
    for row in rows:
        cells = "".join(
            (f"<td style='{_TD}color:#999'>" if i == 6 else f"<td style='{_TD}'>") + esc(c) + "</td>" for i, c in enumerate(row))
        body += f"<tr>{cells}</tr>"
    return f"<table class='rob' style='border-collapse:collapse;font-size:.85rem'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>", note


def level_table(r: Robustness, max_rows: int = DEFAULT_PAGE_SIZE) -> tuple[str, str | None]:
    """Categorical levels: the best Sharpe at each level (each level's other parameters were chosen by argmax)."""
    rows: list[tuple[str, str, str]] = []
    for a in r.axes:
        if a.kind == "categorical" and a.level_best:
            items = sorted(a.level_best.items(), key=lambda kv: -(kv[1] if kv[1] is not None
                                                                   and math.isfinite(kv[1]) else -math.inf))
            rows.extend((a.name, str(level), _fmt(v)) for level, v in items)
    if not rows:
        return "", None
    note = None
    if len(rows) > max_rows:
        note = f"Categorical level table shows the first {max_rows} of {len(rows)} rows."
        rows = rows[:max_rows]
    th = "".join(f"<th style='{_TD}background:#f5f5f5'>{esc(h)}</th>"
                 for h in ("parameter", "level", "best Sharpe at level (ann.)"))
    body = "".join("<tr>" + "".join(f"<td style='{_TD}'>{esc(c)}</td>" for c in row) + "</tr>" for row in rows)
    cap = f"<p class='muted'>{esc(LEVEL_NOTE)} Best level first.</p>"
    return cap + f"<table class='rob' style='border-collapse:collapse;font-size:.85rem'><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>", note


def _ticks(labels: list) -> dict:
    """Show every grid value as a tick when there are few; otherwise leave plotly's automatic ticks."""
    if len(labels) <= MAX_TICK_LABELS:
        return {"tickmode": "array", "tickvals": list(range(len(labels))),
                "ticktext": [plotly_text(x) for x in labels]}
    return {}


def profile_figure(r: Robustness, name: str, figs: Figures) -> str:
    """Sharpe along one ordered axis, other parameters at the best's values, best marked."""
    df = r.profile(name)
    y = df["sharpe_ann"].astype(float)
    x: list = list(range(len(df)))
    ticks = _ticks(list(df["value"]))
    f = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", name="trials on the line"))
    best = df[df["is_best"]]
    if not best.empty:
        idx = [i for i, b in enumerate(df["is_best"]) if bool(b)]
        f.add_trace(go.Scatter(x=idx, y=best["sharpe_ann"].astype(float), mode="markers", name="best",
                               marker={"size": 12, "symbol": "star", "color": "#c00"}))
    f.update_layout(xaxis_title=plotly_text(name) + " (grid values in rank order)",
                    yaxis_title="annualized Sharpe", xaxis=ticks,
                    title={"text": plotly_text(f"{name}: {FIXED}"), "font": {"size": 12}})
    return figs.html(f)


def slice_figure(r: Robustness, xname: str, yname: str, figs: Figures) -> tuple[str | None, str | None]:
    """Slice through the best over two ordered axes (not a max-projection). (html, note)."""
    sf = r.surface(xname, yname)
    cells = sf.shape[0] * sf.shape[1]
    if cells > MAX_PARAM_HEATMAP_CELLS:
        return None, (f"Robustness slice omitted: {cells} cells exceeds the {MAX_PARAM_HEATMAP_CELLS} "
                      "cell limit.")
    if sf.empty:
        return None, None
    xs = [plotly_text(c) for c in sf.columns]
    ys = [plotly_text(i) for i in sf.index]
    f = go.Figure(go.Heatmap(z=sf.to_numpy(), x=xs, y=ys, colorscale="Viridis", name="slice",
                               colorbar={"title": {"text": "annualized Sharpe"}}))
    bx = r.profile(xname)
    by = r.profile(yname)
    bxv = bx.loc[bx["is_best"], "value"]
    byv = by.loc[by["is_best"], "value"]
    if len(bxv) and len(byv):
        f.add_trace(go.Scatter(x=[plotly_text(bxv.iloc[0])], y=[plotly_text(byv.iloc[0])], mode="markers",
                               name="best", marker={"symbol": "star", "size": 14, "color": "#c00"}))
    f.update_layout(xaxis_title=plotly_text(xname), yaxis_title=plotly_text(yname),
                    title={"text": plotly_text(f"{FIXED}; blank cells were not run"), "font": {"size": 12}})
    return figs.html(f), None


def robustness_section(r: Robustness, figs: Figures) -> tuple[str, str, list[str]]:
    """(title, html body, truncation notes). Caller ensures ``r.mode != "none"``."""
    notes: list[str] = []
    if any(d.code == "robust.not_applicable" for d in r.diagnostics):
        return TITLE, f"<p>{esc(NOT_APPLICABLE)}</p>" + _diag_html(r), notes
    opts = ", ".join(f"{k}={v!r}" for k, v in r.to_dict()["options"].items())
    out = [f"<p>{esc(summary_line(r))}</p>", _diag_html(r),
           f'<p class="muted">{esc(CAVEAT)}</p>', f'<p class="muted">{esc(THRESHOLDS)}</p>',
           f'<p class="muted">{esc(FORKING)} Options used: {esc(opts)}.</p>']
    tbl, n = ("", None) if r.mode == "scatter" else axis_table(r)
    if tbl:
        out += [tbl, f'<p class="muted">{esc(ZNOTE)}</p>']
    if n:
        notes.append(n)
    ordered = _ordered(r)
    if r.mode == "lattice" and ordered:
        out.append(f'<p class="muted">{esc(SLICE_NOTE)}</p>')
        shown = ordered[:MAX_ROBUST_PROFILES]
        if len(ordered) > len(shown):
            notes.append(f"Robustness profiles show the {len(shown)} most sensitive of {len(ordered)} ordered "
                         "parameters.")
        for a in shown:
            out.append(f"<h3>{esc(a.name)}</h3>" + profile_figure(r, a.name, figs))
        if len(ordered) >= 2:
            a, b = ordered[0], ordered[1]
            fig, note = slice_figure(r, a.name, b.name, figs)
            if fig:
                out.append(f"<h3>{esc(a.name)} and {esc(b.name)}</h3>" + fig)
            if note:
                notes.append(note)
    elif r.mode == "scatter":
        out.append(f'<p class="muted">{esc(SCATTER_NOTE)}</p>')
    lv, n2 = level_table(r)
    if lv:
        out.append("<h3>Categorical parameters</h3>" + lv)
    if n2:
        notes.append(n2)
    return TITLE, "".join(out), notes


def build(res, figs: Figures) -> tuple[list[tuple[str, str]], list[str]]:
    """The section list (empty when there is nothing to show) and truncation notes."""
    from ..errors import HonestSweepError
    try:
        r = res.robustness()
    except HonestSweepError:
        return [], []
    if r.mode == "none":
        return [], []
    title, body, notes = robustness_section(r, figs)
    return [(title, body)], notes


__all__ = ["TITLE", "build", "robustness_section"]
