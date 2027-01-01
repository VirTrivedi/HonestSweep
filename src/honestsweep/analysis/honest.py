"""``Honest``: the flat, backward-compatible view of an Evidence plus a Verdict."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, fields

from ..diagnostics import Diagnostic
from .evidence import Evidence
from .verdict import Verdict, render_verdict


@dataclass
class Honest:
    best_params: dict
    best_sharpe: float          # per-period
    best_sharpe_ann: float
    n_trials_raw: int           # every distinct (code_hash, params) ever run, incl. failed
    n_trials_ok: int            # ok trials on the current data used for variance/clustering
    n_trials_effective: float | None
    n_trials_effective_simple: float | None
    var_sharpe: float
    psr: float
    dsr_raw_n: float
    dsr_effective_n: float | None   # diagnostic only: not used by the verdict; can pass pure noise
    pbo: float | None
    mintrl_periods: float
    mintrl_years: float
    verdict: str                # text rendered from `verdict_result`; never parse it
    diagnostics: list[Diagnostic] = field(default_factory=list)
    n_trials_external: int = 0  # recorded via Study.add_external_trials; already included in n_trials_raw
    best_autocorr_lag1: float | None = None   # lag-1 autocorrelation of the best trial's returns
    best_autocorr_vif: float | None = None    # 20-lag variance-inflation factor of the best trial's returns
    autocorr_warning: bool = False            # True when the VIF exceeds AUTOCORR_VIF_FLAG; informational only
    n_data_windows: int = 1     # most distinct data hashes seen for any one (code_hash, params)
    n_trials_multi_window: int = 0  # (code_hash, params) pairs run on more than one data hash
    verdict_result: Verdict | None = None     # the structured verdict (status, reasons, policy)
    evidence: Evidence | None = field(default=None, repr=False)   # the measurements behind this view

    @property
    def flags(self) -> list[str]:
        """The messages of ``diagnostics``, in order (kept for one release; prefer ``diagnostics``)."""
        return [d.message for d in self.diagnostics]

    @property
    def survives(self) -> bool:
        """True when the policy said the sweep survives deflation (None verdict_result: False)."""
        return self.verdict_result is not None and self.verdict_result.survives

    def to_dict(self) -> dict:
        d = {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)
             if f.name not in ("diagnostics", "verdict_result", "evidence")}
        d["diagnostics"] = [x.to_dict() for x in self.diagnostics]
        d["flags"] = self.flags
        if self.verdict_result is not None:
            d["verdict_status"] = self.verdict_result.status.value
            d["policy"] = {"name": self.verdict_result.policy, "version": self.verdict_result.policy_version}
        return d

    def __str__(self) -> str:
        return self.verdict


def build_honest(evidence: Evidence, verdict: Verdict) -> Honest:
    """The compatible flat view: evidence numbers, verdict text, and diagnostics in the historical
    order (the policy's first, then the measurement-side ones)."""
    e = evidence
    return Honest(
        best_params=copy.deepcopy(e.best_params), best_sharpe=e.best_sharpe,
        best_sharpe_ann=e.best_sharpe_ann, n_trials_raw=e.n_trials_raw, n_trials_ok=e.n_trials_ok,
        n_trials_effective=e.n_trials_effective, n_trials_effective_simple=e.n_trials_effective_simple,
        var_sharpe=e.var_sharpe, psr=e.psr, dsr_raw_n=e.dsr_raw_n, dsr_effective_n=e.dsr_effective_n,
        pbo=e.pbo, mintrl_periods=e.mintrl_periods, mintrl_years=e.mintrl_years,
        verdict=render_verdict(e, verdict), diagnostics=[*verdict.diagnostics, *e.diagnostics],
        n_trials_external=e.n_trials_external, best_autocorr_lag1=e.autocorr_lag1,
        best_autocorr_vif=e.autocorr_vif,
        autocorr_warning=any(d.code == "autocorr.high" for d in e.diagnostics),
        n_data_windows=e.n_data_windows, n_trials_multi_window=e.n_trials_multi_window,
        verdict_result=verdict, evidence=e)
