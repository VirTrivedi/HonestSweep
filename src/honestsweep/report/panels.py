"""Plain-language summaries for the effective-N and MinTRL panels (pure functions)."""
from __future__ import annotations

import json

import numpy as np

from .adapter import HeadlineView, num
from .render import esc


def periods(v, ppy: int) -> str:
    v = num(v)
    if v is None:
        return "undefined"
    if np.isinf(v):
        return "infinite" if v > 0 else "-inf"
    return f"{v:.0f} periods ({v / ppy:.1f} years)"


def effective_n_summary(h) -> tuple[list[tuple[str, str]], str]:
    """Rows and a plain-language note for the effective-N panel (pure function of Honest)."""
    n_raw, n_ok = h.n_trials_raw, h.n_trials_ok
    eff, simple = num(h.n_trials_effective), num(h.n_trials_effective_simple)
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
    mt = num(getattr(h, "mintrl_periods", None))
    T = num(n_obs)
    rows = [("MinTRL (best config vs SR = 0, 95% confidence)", periods(mt, ppy)),
            ("Observed sample length", "unknown" if T is None else periods(T, ppy))]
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


def panel_html(title: str, rows, note: str, cls: str, chart: str) -> str:
    kv = "".join(f"<tr><td>{esc(a)}</td><td><b>{esc(b)}</b></td></tr>" for a, b in rows)
    return (f"<h2>{esc(title)}</h2><table class=\"kv\">{kv}</table>"
            f"<div class=\"verdict {cls}\">{esc(note)}</div>{chart}")


def summary_rows(v: HeadlineView, ppy: int, external_reasons: str = "") -> list[tuple[str, object]]:
    """Rows of the headline table."""
    def fmt(x):
        return "n/a" if x is None else (f"{x:.3f}" if isinstance(x, float) else str(x))

    rows: list[tuple[str, object]] = [
        ("Best configuration", json.dumps(v.best_params)),
        ("Sharpe (annualized)", fmt(v.best_sharpe_ann)),
        ("Trials N (raw, ever run)", v.n_trials_raw)]
    if v.n_trials_external:
        rows.append(("  of which external", f"{v.n_trials_external} ({external_reasons})"))
    if v.n_trials_multi_window:
        rows.append(("Data windows (N does not grow with them)",
                     f"{v.n_trials_multi_window} trial(s) on up to {v.n_data_windows} data hashes"))
    rows += [
        ("Effective N (ONC-style approx.; diagnostic)", fmt(v.n_trials_effective)),
        ("Effective N (simple; diagnostic)", fmt(v.n_trials_effective_simple)),
        ("PSR (vs 0)", fmt(v.psr)), ("DSR, raw N (used by the verdict)", fmt(v.dsr_raw_n)),
        ("DSR, effective N (diagnostic only; can pass pure noise)", fmt(v.dsr_effective_n)),
        ("PBO", fmt(v.pbo)), ("MinTRL", periods(v.mintrl_periods, ppy)),
        ("Best trial lag-1 autocorrelation", fmt(v.best_autocorr_lag1)),
        ("Best trial variance inflation factor (20 lags)", fmt(v.best_autocorr_vif))]
    return rows
