"""Single-file HTML report."""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .. import __version__
from .. import stats as st

CSS = """body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222}
h1{margin-bottom:.2rem}.verdict{padding:.8rem 1rem;border-radius:6px;margin:1rem 0;font-weight:600}
.bad{background:#fde8e8;color:#8a1c1c}.good{background:#e6f4ea;color:#1e5c2e}
table.kv td{padding:.15rem 1rem .15rem 0}table.t{border-collapse:collapse;font-size:.85rem;width:100%}
table.t th,table.t td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left}
table.t th{cursor:pointer;background:#f5f5f5}.fail{color:#a00}.muted{color:#777;font-size:.85rem}"""

SORT_JS = """document.querySelectorAll('table.t th').forEach((th,i)=>th.addEventListener('click',()=>{
const tb=th.closest('table').tBodies[0],rows=[...tb.rows],d=th.dataset.d=th.dataset.d==='1'?'-1':'1';
rows.sort((a,b)=>{const x=a.cells[i].innerText,y=b.cells[i].innerText,nx=parseFloat(x),ny=parseFloat(y);
return (isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny)*d});rows.forEach(r=>tb.appendChild(r))}))"""


def write_report(res, path: str) -> str:
    if res.ok().empty:
        return _write_no_success_report(res, path)
    h = res.honest()
    ok = res.ok()
    trials = res.trials
    mat = res.returns_matrix()
    ppy = res.ppy
    ann = np.sqrt(ppy)
    figs: list[tuple[str, str]] = []
    embed_js = [True]  # plotly.js is inlined once per report, in the first figure

    def _fig_html(fig):
        fig.update_layout(margin={"l": 40, "r": 20, "t": 40, "b": 40}, height=380,
                          template="simple_white")
        out = fig.to_html(full_html=False, include_plotlyjs=embed_js[0])
        embed_js[0] = False
        return out

    # 2. search-aware curve
    sh = ok["sharpe"].to_numpy()
    best_run, thr = st.running_curve(sh, None)
    x = np.arange(1, len(sh) + 1)
    f = go.Figure([go.Scatter(x=x, y=np.asarray(best_run) * ann, name="running best Sharpe (ann.)"),
                   go.Scatter(x=x, y=np.asarray(thr) * ann, name="deflation threshold SR0(N) (ann.)")])
    f.update_layout(xaxis_title="trials run", yaxis_title="annualized Sharpe")
    figs.append(("Search-aware curve", _fig_html(f)))

    # 3. distribution
    f = go.Figure(go.Histogram(x=sh * ann, nbinsx=40, name="trials"))
    f.add_vline(x=h.best_sharpe_ann, line_color="green", annotation_text="best")
    sr0 = st.expected_max_sharpe(h.n_trials_raw, h.var_sharpe) * ann
    f.add_vline(x=sr0, line_color="red", annotation_text="SR0")
    f.update_layout(xaxis_title="annualized Sharpe", yaxis_title="count")
    figs.append(("Distribution of trial Sharpes", _fig_html(f)))

    # 4. CSCV
    if mat.shape[1] >= 2 and len(mat) >= 4:
        c = st.cscv(mat, S=16)
        f = go.Figure(go.Histogram(x=c.logits, nbinsx=30))
        f.add_vline(x=0, line_color="red")
        f.update_layout(xaxis_title="logit λ (≤0 means overfit)", yaxis_title="combinations")
        figs.append((f"CSCV logits (PBO = {c.pbo:.2f})", _fig_html(f)))
        f = go.Figure(go.Scatter(x=np.asarray(c.is_sharpe) * ann, y=np.asarray(c.oos_sharpe) * ann,
                                 mode="markers", marker={"opacity": .5}))
        f.update_layout(xaxis_title="in-sample Sharpe (ann.)", yaxis_title="out-of-sample Sharpe (ann.)")
        figs.append(("Performance degradation", _fig_html(f)))

    # 5. clusters
    if mat.shape[1] >= 3 and len(mat) >= 10:
        k, _labels, order = st.effective_n_clustering(mat)
        corr = mat.corr().to_numpy()[np.ix_(order, order)]
        f = go.Figure(go.Heatmap(z=corr, zmin=-1, zmax=1, colorscale="RdBu"))
        figs.append((f"Trial clusters ({k} clusters)", _fig_html(f)))

    # 6. parameter heatmap
    pdf = pd.DataFrame([json.loads(p) for p in ok["params"]])
    varying = [c for c in pdf.columns if pdf[c].nunique() > 1]
    if len(varying) == 2:
        pdf["sharpe"] = ok["sharpe"].to_numpy() * ann
        pv = pdf.pivot_table(index=varying[0], columns=varying[1], values="sharpe", aggfunc="max")
        f = go.Figure(go.Heatmap(z=pv.values, x=[str(c) for c in pv.columns],
                                 y=[str(i) for i in pv.index], colorscale="Viridis"))
        f.update_layout(xaxis_title=varying[1], yaxis_title=varying[0])
        figs.append(("Parameter heatmap (annualized Sharpe)", _fig_html(f)))

    # 7. equity
    br = res.best_returns()
    f = go.Figure(go.Scatter(x=br.index.astype(str) if isinstance(br.index, pd.DatetimeIndex)
                             else br.index, y=(1 + br).cumprod(), name="equity"))
    f.update_layout(yaxis_title="growth of 1")
    figs.append(("Equity curve of best configuration", _fig_html(f)))

    # 8. table
    cols = ["trial_id", "params", "status", "n_obs", "sharpe_annualized", "skew", "kurtosis",
            "code_hash", "duration", "error"]
    rows = "".join(
        "<tr class='{}'>{}</tr>".format("fail" if r.status != "ok" else "", "".join(
            f"<td>{html.escape('' if pd.isna(getattr(r, c)) else (f'{getattr(r, c):.4g}' if isinstance(getattr(r, c), float) else str(getattr(r, c))))}</td>"
            for c in cols)) for r in trials.itertuples())
    table = ("<table class='t'><thead><tr>" + "".join(f"<th>{c}</th>" for c in cols) +
             f"</tr></thead><tbody>{rows}</tbody></table>")

    fmt = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    kv = [("Best configuration", json.dumps(h.best_params)),
          ("Sharpe (annualized)", fmt(h.best_sharpe_ann)),
          ("Trials N (raw, ever run)", h.n_trials_raw),
          ("Effective N (ONC-style approx.)", fmt(h.n_trials_effective)),
          ("Effective N (simple)", fmt(h.n_trials_effective_simple)),
          ("PSR (vs 0)", fmt(h.psr)), ("DSR, raw N", fmt(h.dsr_raw_n)),
          ("DSR, effective N", fmt(h.dsr_effective_n)), ("PBO", fmt(h.pbo)),
          ("MinTRL", f"{h.mintrl_periods:.0f} periods ({h.mintrl_years:.1f} years)")]
    kvh = "".join(f"<tr><td>{html.escape(str(a))}</td><td><b>{html.escape(str(b))}</b></td></tr>" for a, b in kv)
    bad = bool(h.flags) and "overfit" in h.verdict
    body = "".join(f"<h2>{html.escape(t)}</h2>{g}" for t, g in figs)
    versions = trials["code_hash"].nunique()
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>honestsweep report: {html.escape(res.study.name)}</title>
<style>{CSS}</style></head><body><h1>{html.escape(res.study.name)}</h1>
<p class="muted">honestsweep {__version__} · {versions} code version(s) seen · {len(trials)} trials on current data</p>
<div class="verdict {'bad' if bad else 'good'}">{html.escape(h.verdict)}</div>
<table class="kv">{kvh}</table>{''.join(f'<p class="muted">• {html.escape(x)}</p>' for x in h.flags)}
{body}<h2>All trials</h2>{table}<script>{SORT_JS}</script></body></html>"""
    Path(path).write_text(page, encoding="utf-8")
    return str(Path(path).resolve())


_MAX_ERR = 300      # characters of an error message / params shown per failure row
_MAX_FAIL_ROWS = 500


def _clip(text, n: int = _MAX_ERR) -> str:
    text = "" if text is None or (isinstance(text, float) and pd.isna(text)) else str(text)
    return text if len(text) <= n else text[:n] + f"... [{len(text) - n} more characters]"


def _write_no_success_report(res, path: str) -> str:
    """Report for a study in which no trial succeeded. honest() stays undefined (and raises);
    this page says so, shows N, and lists the failures. A study with no trials at all raises."""
    trials = res.trials
    if trials.empty:
        raise ValueError("no trials recorded for the current data; nothing to report")
    all_t = res.all_trials
    n_raw = int(all_t.drop_duplicates(["code_hash", "params"]).shape[0])
    failed = trials[trials["status"] != "ok"]
    shown = failed.head(_MAX_FAIL_ROWS)
    rows = "".join(
        "<tr class='fail'>" + "".join(f"<td>{html.escape(_clip(v))}</td>" for v in
                                      (r.trial_id, r.params, r.status, r.code_hash, r.error)) + "</tr>"
        for r in shown.itertuples())
    more = (f"<p class='muted'>Showing the first {len(shown)} of {len(failed)} failed trials.</p>"
            if len(failed) > len(shown) else "")
    head = ["trial_id", "params", "status", "code_hash", "error"]
    table = ("<table class='t'><thead><tr>" + "".join(f"<th>{c}</th>" for c in head) +
             f"</tr></thead><tbody>{rows}</tbody></table>{more}")
    kv = [("Trials N (raw, ever run)", n_raw), ("Trials on current data", len(trials)),
          ("Failed", len(failed)), ("Successful", 0),
          ("Code versions seen", trials["code_hash"].nunique()),
          ("Periods per year", res.ppy)]
    kvh = "".join(f"<tr><td>{html.escape(str(a))}</td><td><b>{html.escape(str(b))}</b></td></tr>"
                  for a, b in kv)
    name = html.escape(res.study.name)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>honestsweep report: {name}</title>
<style>{CSS}</style></head><body><h1>{name}</h1>
<p class="muted">honestsweep {__version__} · {trials["code_hash"].nunique()} code version(s) seen · {len(trials)} trials on current data</p>
<div class="verdict bad">No trial succeeded: all {len(failed)} trials failed, so no Sharpe, deflated Sharpe or overfitting statistics can be computed. N = {n_raw} still counts every failed trial.</div>
<table class="kv">{kvh}</table><h2>Failed trials</h2>{table}<script>{SORT_JS}</script></body></html>"""
    Path(path).write_text(page, encoding="utf-8")
    return str(Path(path).resolve())
