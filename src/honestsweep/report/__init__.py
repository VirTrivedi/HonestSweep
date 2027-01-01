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
from ..errors import AnalysisError
from ..results import autocorr_message

CSS = """body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#222}
h1{margin-bottom:.2rem}.verdict{padding:.8rem 1rem;border-radius:6px;margin:1rem 0;font-weight:600}
.info{background:#eef2f7;color:#223}.warn{background:#fff4d6;color:#6b4e00}.bad{background:#fde8e8;color:#8a1c1c}.good{background:#e6f4ea;color:#1e5c2e}
table.kv td{padding:.15rem 1rem .15rem 0}table.t{border-collapse:collapse;font-size:.85rem;width:100%}
table.t th,table.t td{border-bottom:1px solid #ddd;padding:.25rem .5rem;text-align:left}
table.t th{cursor:pointer;background:#f5f5f5}.fail{color:#a00}.muted{color:#777;font-size:.85rem}"""

SORT_JS = """document.querySelectorAll('table.t th').forEach((th,i)=>th.addEventListener('click',()=>{
const tb=th.closest('table').tBodies[0],rows=[...tb.rows],d=th.dataset.d=th.dataset.d==='1'?'-1':'1';
rows.sort((a,b)=>{const x=a.cells[i].innerText,y=b.cells[i].innerText,nx=parseFloat(x),ny=parseFloat(y);
return (isNaN(nx)||isNaN(ny)?x.localeCompare(y):nx-ny)*d});rows.forEach(r=>tb.appendChild(r))}))"""


def _num(v) -> float | None:
    """float(v) or None for None/NaN/non-numeric (inf is kept)."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(v) else v


def _periods(v, ppy: int) -> str:
    v = _num(v)
    if v is None:
        return "undefined"
    if np.isinf(v):
        return "infinite" if v > 0 else "-inf"
    return f"{v:.0f} periods ({v / ppy:.1f} years)"


def effective_n_summary(h) -> tuple[list[tuple[str, str]], str]:
    """Rows and a plain-language note for the effective-N panel (pure function of Honest)."""
    n_raw, n_ok = h.n_trials_raw, h.n_trials_ok
    eff, simple = _num(h.n_trials_effective), _num(h.n_trials_effective_simple)
    rows = [("N (raw, every distinct trial ever run)", str(n_raw)),
            ("N (successful, on current data)", str(n_ok))]
    if eff is None:
        rows.append(("Effective N (diagnostic; the verdict uses raw N)", "not computed"))
        note = ("Method: none. Effective N needs at least 3 successful trials and 10 shared "
                "observations, so only the raw-N deflated Sharpe, which the verdict uses, is available.")
    else:
        rows.append(("Effective N (diagnostic; the verdict uses raw N)", f"{eff:.0f} (clustering)"))
        note = (f"Method: correlation clustering (ONC-style KMeans, silhouette-selected k) found "
                f"{eff:.0f} effectively independent trial(s) among {n_ok} successful.")
        if n_ok and eff >= n_ok:
            note += " The trials are close to uncorrelated, so deflation is barely reduced."
        elif eff <= 1:
            note += " The trials are nearly identical, so they count as one."
        note += (" Caution: the effective-N deflated Sharpe is a diagnostic, not part of the verdict, "
                 "and it can pass pure noise (in the repository's null calibration, 85-99% of "
                 "independent-noise grids of 250 trials passed it because clustering collapsed the "
                 "count to about 2). The verdict uses the raw-N deflated Sharpe.")
    if simple is not None:
        rows.append(("Effective N, simple fallback (mean correlation)", f"{simple:.1f}"))
    return rows, note


def mintrl_summary(h, n_obs, ppy: int) -> tuple[list[tuple[str, str]], str, str]:
    """Rows, plain-language note and css class ('good'/'bad'/'warn') for the MinTRL panel.

    n_obs is the observed sample length (periods) of the best configuration; may be None.
    """
    mt = _num(getattr(h, "mintrl_periods", None))
    T = _num(n_obs)
    rows = [("MinTRL (best config vs SR = 0, 95% confidence)", _periods(mt, ppy)),
            ("Observed sample length", "unknown" if T is None else _periods(T, ppy))]
    if mt is None:
        return rows, ("MinTRL is undefined for this configuration (non-finite moments or a "
                      "non-positive variance term), so sample adequacy cannot be judged."), "warn"
    if np.isinf(mt):
        return rows, ("MinTRL is infinite: the best Sharpe is not above 0, so no sample length "
                      "would make it significant."), "bad"
    if T is None:
        return rows, "The observed sample length is unavailable, so it cannot be compared with MinTRL.", "warn"
    if T < mt:
        return rows, (f"The sample is shorter than MinTRL: {T:.0f} observed vs {mt:.0f} needed "
                      f"({mt - T:.0f} periods short). At this Sharpe the track record is too short "
                      "to say the true Sharpe exceeds 0 at 95% confidence, before any deflation."), "bad"
    return rows, (f"The sample ({T:.0f} periods) is at least MinTRL ({mt:.0f}). "
                  "This says nothing about selection bias; see the deflated Sharpe above."), "good"


def _plotly_text(v) -> str:
    """Escape ``v`` for plotly titles/tick labels (plotly.js decodes the entities when drawing)."""
    return html.escape(str(v), quote=False)


def _panel(title: str, rows, note: str, cls: str, chart: str) -> str:
    kv = "".join(f"<tr><td>{html.escape(a)}</td><td><b>{html.escape(b)}</b></td></tr>" for a, b in rows)
    return (f"<h2>{html.escape(title)}</h2><table class=\"kv\">{kv}</table>"
            f"<div class=\"verdict {cls}\">{html.escape(note)}</div>{chart}")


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
        # plotly.js renders a small HTML subset (<b>, <br>, <a href>) in titles and tick labels, and
        # decodes entities when drawing, so escape user-controlled text (param names/values).
        f = go.Figure(go.Heatmap(z=pv.values, x=[_plotly_text(c) for c in pv.columns],
                                 y=[_plotly_text(i) for i in pv.index], colorscale="Viridis"))
        f.update_layout(xaxis_title=_plotly_text(varying[1]), yaxis_title=_plotly_text(varying[0]))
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

    # 9. effective N and MinTRL panels
    en_rows, en_note = effective_n_summary(h)
    en_vals = [("N raw", h.n_trials_raw), ("N successful", h.n_trials_ok),
               ("Effective N (ONC-style approx.)", _num(h.n_trials_effective)),
               ("Effective N (simple)", _num(h.n_trials_effective_simple))]
    en_vals = [(a, b) for a, b in en_vals if b is not None]
    f = go.Figure(go.Bar(x=[b for _, b in en_vals], y=[a for a, _ in en_vals], orientation="h"))
    f.update_layout(xaxis_title="number of trials", yaxis={"autorange": "reversed"})
    en_panel = _panel("Effective N vs N", en_rows, en_note,
                      "warn" if _num(h.n_trials_effective) is None else "info", _fig_html(f))
    best_n = ok.loc[ok["trial_id"] == res.best()["trial_id"], "n_obs"]
    n_obs = _num(best_n.iloc[0]) if len(best_n) else None
    mt_rows, mt_note, mt_cls = mintrl_summary(h, n_obs, ppy)
    mt_v = _num(getattr(h, "mintrl_periods", None))
    mt_chart = ""
    if mt_v is not None and np.isfinite(mt_v) and n_obs is not None:
        f = go.Figure(go.Bar(x=[n_obs, mt_v], y=["observed sample", "MinTRL"], orientation="h",
                             marker_color=["#2a6fdb", "#a00" if n_obs < mt_v else "#1e5c2e"]))
        f.update_layout(xaxis_title="periods", yaxis={"autorange": "reversed"})
        mt_chart = _fig_html(f)
    mt_panel = _panel("MinTRL vs observed sample length", mt_rows, mt_note, mt_cls, mt_chart)

    ext = res.study.external_trials()
    ext_reasons = "; ".join(f"{r.n}: {r.reason}" for r in ext.itertuples())
    fmt = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    kv = [("Best configuration", json.dumps(h.best_params)),
          ("Sharpe (annualized)", fmt(h.best_sharpe_ann)),
          ("Trials N (raw, ever run)", h.n_trials_raw),
          *([("  of which external", f"{h.n_trials_external} ({ext_reasons})")] if h.n_trials_external else []),
          *([("Data windows (N does not grow with them)",
              f"{h.n_trials_multi_window} trial(s) on up to {h.n_data_windows} data hashes")]
            if h.n_trials_multi_window else []),
          ("Effective N (ONC-style approx.; diagnostic)", fmt(h.n_trials_effective)),
          ("Effective N (simple; diagnostic)", fmt(h.n_trials_effective_simple)),
          ("PSR (vs 0)", fmt(h.psr)), ("DSR, raw N (used by the verdict)", fmt(h.dsr_raw_n)),
          ("DSR, effective N (diagnostic only; can pass pure noise)", fmt(h.dsr_effective_n)), ("PBO", fmt(h.pbo)),
          ("MinTRL", _periods(h.mintrl_periods, ppy)),
          ("Best trial lag-1 autocorrelation", fmt(h.best_autocorr_lag1)),
          ("Best trial variance inflation factor (20 lags)", fmt(h.best_autocorr_vif))]
    kvh = "".join(f"<tr><td>{html.escape(str(a))}</td><td><b>{html.escape(str(b))}</b></td></tr>" for a, b in kv)
    bad = bool(h.flags) and "overfit" in h.verdict
    body = "".join(f"<h2>{html.escape(t)}</h2>{g}" for t, g in figs)
    body += en_panel + mt_panel
    versions = trials["code_hash"].nunique()
    ac_caution = (f'<div class="verdict warn">{html.escape(autocorr_message(h.best_autocorr_lag1, h.best_autocorr_vif))}</div>'
                  if h.autocorr_warning else "")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>honestsweep report: {html.escape(res.study.name)}</title>
<style>{CSS}</style></head><body><h1>{html.escape(res.study.name)}</h1>
<p class="muted">honestsweep {__version__} · {versions} code version(s) seen · {len(trials)} trials on current data</p>
<div class="verdict {'bad' if bad else 'good'}">{html.escape(h.verdict)}</div>{ac_caution}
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
        raise AnalysisError("no trials recorded for the current data; nothing to report")
    all_t = res.all_trials
    n_raw = int(all_t.drop_duplicates(["code_hash", "params"]).shape[0]) + res.study.ledger.external_total()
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
