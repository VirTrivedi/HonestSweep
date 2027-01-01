"""The ONE place the report reads the analysis result.

That is ``results.Honest`` and its structured ``verdict_result``. Only this module reads them:
sections and templates see ``HeadlineView`` and ``VerdictView`` only.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from ..analysis.verdict import VerdictStatus


def num(v: Any) -> float | None:
    """float(v) or None for None/NaN/non-numeric (inf is kept)."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


@dataclass(frozen=True)
class VerdictView:
    text: str
    style: str  # 'good' | 'bad' | 'warn', derived from the verdict status, never from text
    notes: list[str] = field(default_factory=list)  # one line per diagnostic, in order
    autocorr_warning: bool = False


@dataclass(frozen=True)
class HeadlineView:
    """Everything the summary, effective-N and MinTRL panels read."""

    best_params: dict
    best_sharpe_ann: float
    best_autocorr_lag1: float | None
    best_autocorr_vif: float | None
    n_trials_raw: int
    n_trials_ok: int
    n_trials_external: int
    n_trials_multi_window: int
    n_data_windows: int
    n_trials_effective: float | None
    n_trials_effective_simple: float | None
    psr: float | None
    dsr_raw_n: float | None
    dsr_effective_n: float | None
    pbo: float | None
    mintrl_periods: float | None
    var_sharpe: float


def verdict_style(h) -> str:
    """Style from the structured verdict status, never from the verdict text: 'good' when it
    survives, 'warn' when undefined (or there is no structured verdict), 'bad' when likely overfit."""
    r = getattr(h, "verdict_result", None)
    if r is None or r.status is VerdictStatus.UNDEFINED:
        return "warn"
    return "good" if r.survives else "bad"


def verdict_view(h) -> VerdictView:
    return VerdictView(
        text=str(h.verdict),
        style=verdict_style(h),
        notes=list(h.flags),
        autocorr_warning=bool(h.autocorr_warning),
    )


def headline_view(h) -> HeadlineView:
    return HeadlineView(
        best_params=h.best_params,
        best_sharpe_ann=h.best_sharpe_ann,
        best_autocorr_lag1=h.best_autocorr_lag1,
        best_autocorr_vif=h.best_autocorr_vif,
        n_trials_raw=h.n_trials_raw,
        n_trials_ok=h.n_trials_ok,
        n_trials_external=h.n_trials_external,
        n_trials_multi_window=h.n_trials_multi_window,
        n_data_windows=h.n_data_windows,
        n_trials_effective=h.n_trials_effective,
        n_trials_effective_simple=h.n_trials_effective_simple,
        psr=h.psr,
        dsr_raw_n=h.dsr_raw_n,
        dsr_effective_n=h.dsr_effective_n,
        pbo=h.pbo,
        mintrl_periods=getattr(h, "mintrl_periods", None),
        var_sharpe=h.var_sharpe,
    )
