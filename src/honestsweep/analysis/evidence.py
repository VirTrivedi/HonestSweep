"""Evidence: the measured numbers of a sweep, computed once from one Snapshot.

Evidence holds measurements and the measurement-side diagnostics (few trials, external trials,
environment, autocorrelation, data windows, unusable ledger rows). It holds no judgment: the
thresholds that turn the numbers into a verdict live in ``analysis.verdict``.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .. import diagnostics as dg
from .. import stats as st
from ..diagnostics import Diagnostic
from ..errors import NoSuccessfulTrialsError
from ..stats.core import AUTOCORR_VIF_FLAG
from .snapshot import Snapshot, best_trial, data_window_stats

FEW_TRIALS = 20  # fewer successful trials than this gets an n.few_trials caution


def autocorr_diagnostic(ac1, vif) -> Diagnostic | None:
    """The ``autocorr.high`` diagnostic when the VIF exceeds AUTOCORR_VIF_FLAG, else None. The one predicate."""
    return dg.autocorr_high(ac1, vif, AUTOCORR_VIF_FLAG) if vif is not None and vif > AUTOCORR_VIF_FLAG else None


def autocorr_message(ac1, vif) -> str:
    """Caution text shown in flags, the report and `honestsweep show` when the best trial's returns
    are serially correlated. Does not change any statistic or the verdict."""
    return dg.autocorr_high(ac1, vif, AUTOCORR_VIF_FLAG).message


def autocorr_measure(returns) -> tuple[float | None, float | None]:
    """(lag-1 autocorrelation, 20-lag VIF) of a returns series; None where undefined."""
    r = np.asarray(returns, dtype=float)
    ac1, vif = st.lag1_autocorr(r), st.autocorr_vif(r)
    return (None if np.isnan(ac1) else float(ac1)), (None if np.isnan(vif) else float(vif))


def freeze(value):
    """Read-only deep copy: dicts become mappingproxy, lists tuples."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(v) for v in value)
    return value


def thaw(value):
    """Plain mutable deep copy of a frozen value (mappingproxy -> dict, tuple -> list)."""
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw(v) for v in value]
    return value


@dataclass(frozen=True)
class Evidence:
    best_params: Mapping  # read-only (frozen deep copy); ``thaw`` gives a mutable one
    best_cache_key: str
    best_sharpe: float            # per-period
    best_sharpe_ann: float
    n_obs: int                    # observations behind the best Sharpe (T)
    skew: float
    kurtosis: float
    n_trials_raw: int
    n_trials_ok: int
    n_trials_external: int        # already included in n_trials_raw
    n_trials_effective: float | None          # diagnostic
    n_trials_effective_simple: float | None   # diagnostic
    var_sharpe: float
    psr: float
    dsr_raw_n: float
    dsr_effective_n: float | None   # diagnostic only
    pbo: float | None
    mintrl_periods: float
    mintrl_years: float
    autocorr_lag1: float | None     # diagnostic of the best trial's returns (iid assumption of PSR/DSR)
    autocorr_vif: float | None
    n_data_windows: int
    n_trials_multi_window: int
    periods_per_year: float
    data_hash: str | None
    diagnostics: tuple[Diagnostic, ...] = ()    # measurement-side only; policy diagnostics are on the Verdict
    sharpe_se_model: str = "iid"


def compute_evidence(snap: Snapshot, S: int = 16, seed: int = 0) -> Evidence:
    """Measure the sweep in ``snap``. Raises NoSuccessfulTrialsError if no trial succeeded."""
    ok = snap.ok
    if ok.empty:
        raise NoSuccessfulTrialsError("no successful trials")
    n_ext = snap.n_external
    n_raw = snap.n_trials
    n_win, n_multi = data_window_stats(snap.all_trials)
    best = best_trial(ok, snap.ppy)
    brow = ok[ok["cache_key"] == best["cache_key"]].iloc[0]
    sr, T = best["sharpe"], int(brow["n_obs"])
    skew, kurt = float(brow["skew"]), float(brow["kurtosis"])
    sharpes = ok["sharpe"].to_numpy()
    var_all = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0

    mat = snap.matrix()  # shared, not modified here; the clustering and CSCV are computed once per snapshot
    n_eff = n_eff_simple = pbo = None
    var_eff = var_all
    if mat.shape[1] >= 3 and len(mat) >= 10:
        k, labels, _ = snap.clustering(seed)
        n_eff = float(k)
        reps = st.cluster_representatives(mat, labels)
        rs = np.array([st.sharpe(reps[c]) for c in reps.columns])
        if len(rs) > 1:
            var_eff = float(np.var(rs, ddof=1))
        n_eff_simple = snap.n_eff_simple()
    if mat.shape[1] >= 2 and len(mat) >= 4:
        pbo = float(snap.cscv(S, seed).pbo)

    psr0 = st.psr(sr, T, skew, kurt, 0.0)
    dsr_raw = st.dsr(sr, T, skew, kurt, n_raw, var_all)
    dsr_eff = st.dsr(sr, T, skew, kurt, n_eff, var_eff) if n_eff else None
    mt = st.mintrl(sr, skew, kurt)
    ac1, vif = autocorr_measure(snap.returns(best["cache_key"]).to_numpy(dtype=float))

    diags: list[Diagnostic] = []
    if len(sharpes) < FEW_TRIALS:
        diags.append(dg.few_trials(len(sharpes)))
    if snap.invalid_keys:
        diags.append(dg.invalid_keys(snap.invalid_rows, snap.invalid_keys))
    if n_ext:
        diags.append(dg.external_trials(n_ext))
    if snap.env_diagnostic is not None:
        diags.append(snap.env_diagnostic)
    diags.extend(snap.study_diagnostics)
    if (d := autocorr_diagnostic(ac1, vif)) is not None:
        diags.append(d)
    if (d := dg.data_windows(n_win, n_multi)) is not None:
        diags.append(d)
    return Evidence(
        best_params=freeze(best["params"]), best_cache_key=best["cache_key"], best_sharpe=sr,
        best_sharpe_ann=best["sharpe_annualized"], n_obs=T, skew=skew, kurtosis=kurt,
        n_trials_raw=n_raw, n_trials_ok=len(ok), n_trials_external=n_ext,
        n_trials_effective=n_eff, n_trials_effective_simple=n_eff_simple, var_sharpe=var_all,
        psr=float(psr0), dsr_raw_n=float(dsr_raw),
        dsr_effective_n=None if dsr_eff is None else float(dsr_eff), pbo=pbo,
        mintrl_periods=float(mt), mintrl_years=float(mt / snap.ppy),
        autocorr_lag1=ac1, autocorr_vif=vif, n_data_windows=n_win, n_trials_multi_window=n_multi,
        periods_per_year=snap.ppy, data_hash=snap.data_hash, diagnostics=tuple(diags))
