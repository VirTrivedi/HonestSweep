"""Sharpe, PSR, DSR, MinTRL and the search-aware running curve."""
from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy import stats as _st

EULER_GAMMA = 0.5772156649015329


# A series whose std is below this fraction of its RMS level is constant up to float
# round-off (np.std(np.full(50, 0.1)) ~ 1e-17), not a series with a huge Sharpe.
_CONST_REL_TOL = 1e-12


def _is_constant(r: np.ndarray, sd: float) -> bool:
    rms = float(np.sqrt(np.mean(r * r)))
    return not sd > _CONST_REL_TOL * rms


def sharpe(returns) -> float:
    """Per-period Sharpe: mean / std (ddof=1). NaN if <2 obs; 0.0 if std is 0."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or _is_constant(r, sd):
        return 0.0
    return float(r.mean() / sd)


def moments(returns) -> tuple[float, float]:
    """(skewness, kurtosis) with NON-excess kurtosis (normal -> 3). Biased (population) estimators."""
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 3 or _is_constant(r, r.std()):
        return 0.0, 3.0
    return float(_st.skew(r)), float(_st.kurtosis(r, fisher=False))


def _denom_sq(sr: float, skew: float, kurt: float) -> float:
    return 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr


def psr(sr: float, T: int, skew: float, kurt: float, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012).

    PSR(SR*) = Phi((SR - SR*) sqrt(T-1) / sqrt(1 - g3 SR + (g4-1)/4 SR^2)),
    kurt is non-excess. Returns NaN if the variance term is non-positive.
    """
    d = _denom_sq(sr, skew, kurt)
    if T < 2 or not d > 0:
        return float("nan")
    return float(_st.norm.cdf((sr - sr_benchmark) * math.sqrt(T - 1) / math.sqrt(d)))


def expected_max_sharpe(n_trials: float, var_sharpe: float) -> float:
    """SR0 = sqrt(V) ((1-g) Phi^-1(1-1/N) + g Phi^-1(1-1/(N e))). 0.0 for N<=1 or V<=0."""
    if n_trials is None or n_trials <= 1 or not var_sharpe > 0:
        return 0.0
    n = float(n_trials)
    g = EULER_GAMMA
    return float(
        math.sqrt(var_sharpe)
        * ((1 - g) * _st.norm.ppf(1 - 1 / n) + g * _st.norm.ppf(1 - 1 / (n * math.e)))
    )


def dsr(sr: float, T: int, skew: float, kurt: float, n_trials: float, var_sharpe: float) -> float:
    """Deflated Sharpe ratio = PSR with benchmark SR0(n_trials, var_sharpe)."""
    return psr(sr, T, skew, kurt, expected_max_sharpe(n_trials, var_sharpe))


def mintrl(sr: float, skew: float, kurt: float, sr_benchmark: float = 0.0, alpha: float = 0.05) -> float:
    """Minimum track record length in periods:
    1 + (1 - g3 SR + (g4-1)/4 SR^2) (Z_alpha / (SR - SR*))^2. inf if SR <= SR*."""
    if sr <= sr_benchmark:
        return float("inf")
    d = _denom_sq(sr, skew, kurt)
    if not d > 0:
        return float("nan")
    z = _st.norm.ppf(1 - alpha)
    return float(1.0 + d * (z / (sr - sr_benchmark)) ** 2)


def running_curve(
    sharpes_in_order,
    var_sharpe_fn_or_value: None | float | Callable[[np.ndarray], float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Running best Sharpe and running SR0(N) for N=1..n.

    var_sharpe_fn_or_value: None -> expanding variance of Sharpes seen so far
    (ddof=1, 0 for N<2); float -> fixed V; callable(prefix_array) -> V.
    Returns (running_best, running_sr0), each of length n.
    """
    s = np.asarray(sharpes_in_order, dtype=float)
    n = s.size
    best = np.fmax.accumulate(s) if n else s.copy()
    sr0 = np.zeros(n)
    for i in range(n):
        N = i + 1
        prefix = s[:N]
        if var_sharpe_fn_or_value is None:
            v = float(np.nanvar(prefix, ddof=1)) if N >= 2 else 0.0
        elif callable(var_sharpe_fn_or_value):
            v = float(var_sharpe_fn_or_value(prefix))
        else:
            v = float(var_sharpe_fn_or_value)
        sr0[i] = expected_max_sharpe(N, v)
    return best, sr0


AUTOCORR_LAGS = 20
AUTOCORR_VIF_FLAG = 2.0


def lag1_autocorr(returns) -> float:
    """Lag-1 sample autocorrelation (mean-centred); NaN for fewer than 3 observations or zero variance."""
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 3:
        return float("nan")
    xc = x - x.mean()
    d = float(xc @ xc)
    return float(xc[:-1] @ xc[1:]) / d if d > 0 else float("nan")


def autocorr_vif(returns, lags: int = AUTOCORR_LAGS) -> float:
    """Variance-inflation factor of the mean of a serially correlated series (Bartlett weights):

    VIF = 1 + 2 sum_{k=1..q} (1 - k/(q+1)) rho_k, clipped to >= 1.

    1 for independent returns; the PSR/DSR standard error assumes 1. Positive autocorrelation
    (smoothed P&L, overlapping holdings, stale prices) gives VIF > 1 and a Sharpe that looks more
    significant than it is. Same definition as ``benchmarks/correlated_grid_fp.py`` (q = 20).
    NaN for fewer than ``lags + 2`` finite observations.
    """
    x = np.asarray(returns, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < lags + 2:
        return float("nan")
    xc = x - x.mean()
    d = float(xc @ xc)
    if d == 0:
        return 1.0
    v = 1.0
    for k in range(1, lags + 1):
        v += 2.0 * (1 - k / (lags + 1)) * float(xc[:-k] @ xc[k:]) / d
    return max(v, 1.0)
