"""Plotly figure builders. Each returns one figure's HTML; plotly.js is inlined once per page."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .. import stats as st
from .adapter import HeadlineView, num
from .analysis import ReportData, cluster_heatmap_data, trial_sample
from .constants import MAX_PARAM_HEATMAP_CELLS


def plotly_text(v) -> str:
    """Escape ``v`` for plotly titles/tick labels (plotly.js decodes the entities when drawing)."""
    return html.escape(str(v), quote=False)


class Figures:
    """Turns figures into HTML, embedding plotly.js in the first one only."""

    def __init__(self) -> None:
        self._embed_js = True

    def html(self, fig: go.Figure) -> str:
        fig.update_layout(margin={"l": 40, "r": 20, "t": 40, "b": 40}, height=380,
                          template="simple_white")
        out = fig.to_html(full_html=False, include_plotlyjs=self._embed_js)
        self._embed_js = False
        return out


def search_curve(data: ReportData, figs: Figures) -> str:
    sh = data.ok["sharpe"].to_numpy()
    best_run, thr = st.running_curve(sh, None)
    x = np.arange(1, len(sh) + 1)
    f = go.Figure([go.Scatter(x=x, y=np.asarray(best_run) * data.ann, name="running best Sharpe (ann.)"),
                   go.Scatter(x=x, y=np.asarray(thr) * data.ann, name="deflation threshold SR0(N) (ann.)")])
    f.update_layout(xaxis_title="trials run", yaxis_title="annualized Sharpe")
    return figs.html(f)


def sharpe_distribution(data: ReportData, v: HeadlineView, figs: Figures) -> str:
    f = go.Figure(go.Histogram(x=data.ok["sharpe"].to_numpy() * data.ann, nbinsx=40, name="trials"))
    f.add_vline(x=v.best_sharpe_ann, line_color="green", annotation_text="best")
    sr0 = st.expected_max_sharpe(v.n_trials_raw, v.var_sharpe) * data.ann
    f.add_vline(x=sr0, line_color="red", annotation_text="SR0")
    f.update_layout(xaxis_title="annualized Sharpe", yaxis_title="count")
    return figs.html(f)


def cscv_logits(data: ReportData, figs: Figures) -> tuple[str, str]:
    """(title, html); needs data.cscv."""
    c = data.cscv
    assert c is not None
    f = go.Figure(go.Histogram(x=c.logits, nbinsx=30))
    f.add_vline(x=0, line_color="red")
    f.update_layout(xaxis_title="logit λ (≤0 means overfit)", yaxis_title="combinations")
    return f"CSCV logits (PBO = {c.pbo:.2f})", figs.html(f)


def cscv_degradation(data: ReportData, figs: Figures) -> str:
    c = data.cscv
    assert c is not None
    f = go.Figure(go.Scatter(x=np.asarray(c.is_sharpe) * data.ann, y=np.asarray(c.oos_sharpe) * data.ann,
                             mode="markers", marker={"opacity": .5}))
    f.update_layout(xaxis_title="in-sample Sharpe (ann.)", yaxis_title="out-of-sample Sharpe (ann.)")
    return figs.html(f)


def cluster_heatmap(data: ReportData, figs: Figures) -> tuple[str, str, str | None]:
    """k x k correlation of cluster representatives: (title, html, note)."""
    assert data.clusters is not None
    corr, names, note = cluster_heatmap_data(data)
    f = go.Figure(go.Heatmap(z=corr, x=names, y=names, zmin=-1, zmax=1, colorscale="RdBu"))
    f.update_layout(yaxis={"autorange": "reversed"})
    return f"Trial clusters ({data.clusters.k} clusters)", figs.html(f), note


def trial_correlation(data: ReportData, figs: Figures) -> tuple[str, str, str | None]:
    """Trial-by-trial correlation in cluster order, at most MAX_TRIAL_COLUMNS trials."""
    pos, note = trial_sample(data)
    corr = data.mat.iloc[:, pos].corr().to_numpy()
    f = go.Figure(go.Heatmap(z=corr, zmin=-1, zmax=1, colorscale="RdBu"))
    n_all = data.mat.shape[1]
    title = (f"Trial correlation ({n_all} trials)" if len(pos) == n_all
             else f"Trial correlation ({len(pos)} of {n_all} trials)")
    return title, figs.html(f), note


def param_heatmap(data: ReportData, figs: Figures) -> tuple[str | None, str | None]:
    """(html, note) for grids with exactly two varying parameters, else (None, note-or-None)."""
    pdf = pd.DataFrame([json.loads(p) for p in data.ok["params"]])
    varying = [c for c in pdf.columns if pdf[c].nunique() > 1]
    if len(varying) != 2:
        return None, None
    cells = pdf[varying[0]].nunique() * pdf[varying[1]].nunique()
    if cells > MAX_PARAM_HEATMAP_CELLS:
        return None, (f"Parameter heatmap omitted: {cells} cells exceeds the {MAX_PARAM_HEATMAP_CELLS} "
                      "cell limit.")
    pdf["sharpe"] = data.ok["sharpe"].to_numpy() * data.ann
    pv = pdf.pivot_table(index=varying[0], columns=varying[1], values="sharpe", aggfunc="max")
    # plotly.js renders a small HTML subset (<b>, <br>, <a href>) in titles and tick labels, and
    # decodes entities when drawing, so escape user-controlled text (param names/values).
    f = go.Figure(go.Heatmap(z=pv.values, x=[plotly_text(c) for c in pv.columns],
                             y=[plotly_text(i) for i in pv.index], colorscale="Viridis"))
    f.update_layout(xaxis_title=plotly_text(varying[1]), yaxis_title=plotly_text(varying[0]))
    return figs.html(f), None


def equity_curve(data: ReportData, figs: Figures) -> str:
    br = data.best_returns
    f = go.Figure(go.Scatter(x=br.index.astype(str) if isinstance(br.index, pd.DatetimeIndex)
                             else br.index, y=(1 + br).cumprod(), name="equity"))
    f.update_layout(yaxis_title="growth of 1")
    return figs.html(f)


def effective_n_bars(v: HeadlineView, figs: Figures) -> str:
    vals = [("N raw", v.n_trials_raw), ("N successful", v.n_trials_ok),
            ("Effective N (ONC-style approx.)", num(v.n_trials_effective)),
            ("Effective N (simple)", num(v.n_trials_effective_simple))]
    vals = [(a, b) for a, b in vals if b is not None]
    f = go.Figure(go.Bar(x=[b for _, b in vals], y=[a for a, _ in vals], orientation="h"))
    f.update_layout(xaxis_title="number of trials", yaxis={"autorange": "reversed"})
    return figs.html(f)


def mintrl_bars(n_obs: float, mintrl: float, figs: Figures) -> str:
    f = go.Figure(go.Bar(x=[n_obs, mintrl], y=["observed sample", "MinTRL"], orientation="h",
                         marker_color=["#2a6fdb", "#a00" if n_obs < mintrl else "#1e5c2e"]))
    f.update_layout(xaxis_title="periods", yaxis={"autorange": "reversed"})
    return figs.html(f)
