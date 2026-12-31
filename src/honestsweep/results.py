from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import stats as st
from .ledger import _SAFE_KEY


def check_periods_per_year(value, source: str = "periods_per_year"):
    """Validate an annualization factor: a finite real number > 0 (bool and str are rejected).
    Returns an int when the value is whole (252.0 -> 252), else the float. Raises ValueError."""
    ok = isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool)
    if not ok or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{source} must be a positive finite number (e.g. 252 for daily bars), "
                         f"got {value!r}")
    return int(value) if float(value).is_integer() else float(value)


def periods_per_year_from_meta(raw, default=252):
    """Parse the `periods_per_year` ledger meta value (stored as text); `default` if absent."""
    if raw is None:
        return default
    try:
        value = float(raw)
    except (TypeError, ValueError):
        value = raw
    try:
        return check_periods_per_year(value, "periods_per_year in the ledger meta table")
    except ValueError as e:
        raise ValueError(f"{e}; the ledger is corrupt or was edited by hand. Re-run with "
                         "periods_per_year=... to overwrite it") from None
from .stats.core import AUTOCORR_VIF_FLAG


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
    verdict: str
    flags: list[str] = field(default_factory=list)
    n_trials_external: int = 0  # recorded via Study.add_external_trials; already included in n_trials_raw
    best_autocorr_lag1: float | None = None   # lag-1 autocorrelation of the best trial's returns
    best_autocorr_vif: float | None = None    # 20-lag variance-inflation factor of the best trial's returns
    autocorr_warning: bool = False            # True when the VIF exceeds AUTOCORR_VIF_FLAG; informational only
    n_data_windows: int = 1     # most distinct data hashes seen for any one (code_hash, params)
    n_trials_multi_window: int = 0  # (code_hash, params) pairs run on more than one data hash

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def __str__(self) -> str:
        return self.verdict


def autocorr_message(ac1, vif) -> str:
    """Caution text shown in flags, the report and `honestsweep show` when the best trial's returns
    are serially correlated. Does not change any statistic or the verdict."""
    lag = "n/a" if ac1 is None else f"{ac1:.2f}"
    return (f"caution: the best trial's returns are autocorrelated (lag-1 {lag}, variance inflation "
            f"factor {vif:.1f} > {AUTOCORR_VIF_FLAG:g}); PSR and DSR as implemented here assume "
            "independent returns, so the deflated Sharpe probability is probably overconfident "
            "(verdict unchanged)")


def data_window_stats(trials: pd.DataFrame) -> tuple[int, int]:
    """(most data hashes seen for one (code_hash, params), number of pairs seen on more than one).

    N does not grow with data windows; this only measures how much of the ledger is the same
    trials rerun on different data.
    """
    if trials.empty:
        return 1, 0
    per_pair = trials.groupby(["code_hash", "params"])["data_hash"].nunique()
    return int(per_pair.max()), int((per_pair > 1).sum())


def data_window_message(n_windows: int, n_pairs: int) -> str:
    return (f"{n_pairs} trial(s) were run on up to {n_windows} different data hashes (windows or universes). "
            "The multiple-testing count N does not grow with data windows, so it may understate the search; "
            "make the window a parameter to count it.")


class Results:
    """View of a study's current-data trials, deduplicated by cache_key (latest ok row wins), in run order."""

    def __init__(self, study, periods_per_year: int = 252):
        self.study = study
        self.ppy = check_periods_per_year(periods_per_year)
        self._honest: Honest | None = None
        self._honest_sig: tuple | None = None
        self._cache: dict = {}
        self._skipped: set = set()   # unsafe cache_keys already warned about

    # -- data ------------------------------------------------------------------
    @property
    def all_trials(self) -> pd.DataFrame:
        return self.study.ledger.trials()

    @property
    def trials(self) -> pd.DataFrame:
        df = self.all_trials
        df = df[df["data_hash"] == self.study._data_hash]
        bad = pd.Series([not (isinstance(k, str) and _SAFE_KEY.fullmatch(k)) for k in df["cache_key"]],
                        index=df.index, dtype=bool)
        if bad.any():  # a shared or merged ledger can hold a key that is not a safe file name
            fresh = {repr(k) for k in df.loc[bad, "cache_key"]} - self._skipped
            if fresh:
                self._skipped |= fresh
                warnings.warn(f"ignoring {int(bad.sum())} ledger row(s) with an invalid cache_key "
                              f"({', '.join(sorted(fresh)[:3])}): they have no returns file and are "
                              "left out of results, but still count toward N", stacklevel=2)
            df = df[~bad]
        df = df.assign(_ok=(df["status"] == "ok").astype(int))
        df = df.sort_values(["_ok", "trial_id"], ascending=[False, False]).drop_duplicates("cache_key")  # latest ok row wins
        # run order: by sweep, then by position in that sweep's grid (not completion order,
        # which varies with n_jobs), so the running-best/SR0 curve is reproducible
        df = df.assign(_run=df["run_id"].fillna(0), _pos=df["grid_pos"].fillna(df["trial_id"]))
        df = df.sort_values(["_run", "_pos", "trial_id"]).drop(columns=["_ok", "_run", "_pos"])
        df = df.reset_index(drop=True)
        df["sharpe_annualized"] = df["sharpe"] * np.sqrt(self.ppy)
        return df

    def ok(self) -> pd.DataFrame:
        t = self.trials
        return t[t["status"] == "ok"].reset_index(drop=True)

    def returns_matrix(self) -> pd.DataFrame:
        ok = self.ok()
        cols = {k: self.study.ledger.load_returns(k) for k in ok["cache_key"]}
        if not cols:
            return pd.DataFrame()
        return pd.concat(cols, axis=1, join="inner").dropna()

    def best(self) -> dict:
        return self._best_of(self.ok())

    def _best_of(self, ok: pd.DataFrame) -> dict:
        if ok.empty:
            raise ValueError("no successful trials")
        row = ok.loc[ok["sharpe"].idxmax()]
        return {"params": json.loads(row["params"]), "sharpe": float(row["sharpe"]),
                "sharpe_annualized": float(row["sharpe"] * np.sqrt(self.ppy)),
                "cache_key": row["cache_key"], "trial_id": int(row["trial_id"])}

    def best_returns(self) -> pd.Series:
        return self.study.ledger.load_returns(self.best()["cache_key"])

    def _autocorrelation(self, cache_key: str | None = None) -> tuple[float | None, float | None]:
        """(lag-1 autocorrelation, 20-lag VIF) of the given trial's returns; None where undefined."""
        if cache_key is None:
            cache_key = self.best()["cache_key"]
        r = self.study.ledger.load_returns(cache_key).to_numpy(dtype=float)
        ac1, vif = st.lag1_autocorr(r), st.autocorr_vif(r)
        return (None if np.isnan(ac1) else float(ac1)), (None if np.isnan(vif) else float(vif))

    # -- statistics ------------------------------------------------------------
    def honest(self, S: int = 16, seed: int = 0) -> Honest:
        sig = (self.study.ledger.signature(), S, seed)
        if self._honest is not None and self._honest_sig == sig:
            return self._honest
        all_t = self.all_trials
        n_ext = self.study.ledger.external_total()
        n_raw = int(all_t.drop_duplicates(["code_hash", "params"]).shape[0]) + n_ext
        n_win, n_multi = data_window_stats(all_t)
        ok = self.ok()
        if ok.empty:
            raise ValueError("no successful trials")
        best = self._best_of(ok)  # same snapshot as `ok`: a concurrent writer cannot split them
        brow = ok[ok["cache_key"] == best["cache_key"]].iloc[0]
        sr, T = best["sharpe"], int(brow["n_obs"])
        skew, kurt = float(brow["skew"]), float(brow["kurtosis"])
        sharpes = ok["sharpe"].to_numpy()
        var_all = float(np.var(sharpes, ddof=1)) if len(sharpes) > 1 else 0.0

        mat = self.returns_matrix()
        n_eff = n_eff_simple = pbo = None
        var_eff = var_all
        if mat.shape[1] >= 3 and len(mat) >= 10:
            k, labels, _ = st.effective_n_clustering(mat, seed=seed)
            n_eff = float(k)
            reps = st.cluster_representatives(mat, labels)
            rs = np.array([st.sharpe(reps[c]) for c in reps.columns])
            if len(rs) > 1:
                var_eff = float(np.var(rs, ddof=1))
            n_eff_simple = float(st.effective_n_fallback(mat))
        if mat.shape[1] >= 2 and len(mat) >= 4:
            pbo = float(st.cscv(mat, S=S, seed=seed).pbo)

        psr0 = st.psr(sr, T, skew, kurt, 0.0)
        dsr_raw = st.dsr(sr, T, skew, kurt, n_raw, var_all)
        dsr_eff = st.dsr(sr, T, skew, kurt, n_eff, var_eff) if n_eff else None
        mt = st.mintrl(sr, skew, kurt)

        ac1, vif = self._autocorrelation(best["cache_key"])
        flags = []
        undefined = not np.isfinite(dsr_raw) or (pbo is not None and not np.isfinite(pbo))
        if undefined:
            flags.append("deflated Sharpe probability or PBO is undefined (NaN): "
                         "returns contain non-finite values or degenerate statistics")
        if dsr_raw < 0.95:
            flags.append(f"deflated Sharpe probability {dsr_raw:.2f} < 0.95 at N={n_raw}")
        if dsr_eff is not None and dsr_eff >= 0.95 > dsr_raw:
            flags.append(f"effective-N deflated Sharpe probability {dsr_eff:.2f} is a diagnostic only "
                         "(it can pass pure noise); the verdict uses the raw-N figure")
        if pbo is not None and pbo > 0.5:
            flags.append(f"probability of backtest overfitting {pbo:.2f} > 0.5")
        if len(sharpes) < 20:
            flags.append("few trials: statistics are rough")
        if self._skipped:
            flags.append(f"{len(self._skipped)} ledger row key(s) with an invalid cache_key were "
                         "ignored (no returns file); they still count toward raw N")
        if n_ext:
            flags.append(f"{n_ext} external trials count toward raw N only; effective N is "
                         "estimated from locally recorded trials")
        env_msg = self.study.ledger.env_warning()
        if env_msg:
            flags.append(env_msg)
        ac_warn = vif is not None and vif > AUTOCORR_VIF_FLAG
        if ac_warn:
            flags.append(autocorr_message(ac1, vif))
        if n_multi:
            msg = data_window_message(n_win, n_multi)
            flags.append(msg)
            warnings.warn(msg, UserWarning, stacklevel=2)
        verdict = (f"best Sharpe {best['sharpe_annualized']:.2f} (annualized) after {n_raw} trials"
                   + (f" ({n_ext} run externally)" if n_ext else "") + "; "
                   f"deflated Sharpe probability {dsr_raw:.2f}"
                   + (f"; probability of backtest overfitting {pbo:.2f}" if pbo is not None else "")
                   + ": " + ("undefined (non-finite statistics)" if undefined
                             else "likely overfit" if (dsr_raw < 0.95 or (pbo or 0) > 0.5)
                             else "survives deflation"))
        self._honest = Honest(
            best_params=best["params"], best_sharpe=sr, best_sharpe_ann=best["sharpe_annualized"],
            n_trials_raw=n_raw, n_trials_ok=len(ok), n_trials_effective=n_eff,
            n_trials_effective_simple=n_eff_simple, var_sharpe=var_all, psr=float(psr0),
            dsr_raw_n=float(dsr_raw), dsr_effective_n=None if dsr_eff is None else float(dsr_eff),
            pbo=pbo, mintrl_periods=float(mt), mintrl_years=float(mt / self.ppy), verdict=verdict,
            flags=flags, n_trials_external=n_ext,
            best_autocorr_lag1=ac1, best_autocorr_vif=vif, autocorr_warning=ac_warn,
            n_data_windows=n_win, n_trials_multi_window=n_multi)
        self._honest_sig = sig
        return self._honest

    def report(self, path: str = "report.html") -> str:
        from .report import write_report
        return write_report(self, path)
