"""Sharpe, PSR, DSR, MinTRL and the search-aware running curve."""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from scipy import stats as _st
else:

    class _LazyScipyStats:
        """Defers `import scipy.stats` (about 0.5 s) to the first attribute access."""

        def __getattr__(self, name):
            from scipy import stats

            return getattr(stats, name)

    _st = _LazyScipyStats()

EULER_GAMMA = 0.5772156649015329


# Invalid-input policy for every function in this package (see docs/statistics.md):
#   * invalid PARAMETERS (wrong shape or length, n_trials < 1, alpha outside (0, 1), ...)
#     raise ValueError;
#   * bad DATA (inf or NaN values, too few observations, undefined quantities) gives NaN.
#     NaN entries in a returns series are missing observations and are dropped; +-inf is
#     corrupt data and makes the result NaN.

# A series whose std is below this fraction of its RMS level is constant up to float
# round-off, not a series with a huge Sharpe. np.std(np.full(50, 0.1)) is ~1e-17, and a
# variance computed from running sums (cscv) carries ~1e-8 relative noise, so one shared
# threshold sits safely above both.
CONST_REL_TOL = 1e-7


def is_constant(sd, rms):
    """True where `sd` is zero up to round-off relative to the RMS level `rms` (array-aware).
    The single constant-series test shared by sharpe, moments and cscv."""
    return ~(np.asarray(sd) > CONST_REL_TOL * np.asarray(rms))


def _series(returns) -> np.ndarray | None:
    """1-D float array with NaN dropped, or None if it holds +-inf. ValueError if not 1-D."""
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1:
        raise ValueError(f"returns must be 1-D, got shape {r.shape}")
    r = r[~np.isnan(r)]
    return None if np.isinf(r).any() else r


def _is_constant(r: np.ndarray, sd: float) -> bool:
    return bool(is_constant(sd, np.sqrt(np.mean(r * r))))


def sharpe(returns) -> float:
    """Per-period Sharpe: mean / std (ddof=1). NaN if <2 obs or any inf; 0.0 if std is 0.
    Raises ValueError if `returns` is not 1-D."""
    r = _series(returns)
    if r is None or r.size < 2:
        return float("nan")
    sd = r.std(ddof=1)
    if not np.isfinite(sd):
        return float("nan")
    if _is_constant(r, sd):
        return 0.0
    return float(r.mean() / sd)


def moments(returns) -> tuple[float, float]:
    """(skewness, kurtosis) with NON-excess kurtosis (normal -> 3). Biased (population) estimators.
    (0.0, 3.0) for <3 obs or a constant series; (nan, nan) if any value is inf.
    Raises ValueError if `returns` is not 1-D."""
    r = _series(returns)
    if r is None:
        return float("nan"), float("nan")
    if r.size < 3 or _is_constant(r, r.std()):
        return 0.0, 3.0
    return _biased_moments(r)


def _biased_moments(r: np.ndarray) -> tuple[float, float]:
    """Biased skewness m3 / m2**1.5 and non-excess kurtosis m4 / m2**2 of a 1-D float array.

    The same operations as ``scipy.stats.skew`` / ``kurtosis(fisher=False)`` (central moments as means
    of powers of the demeaned data; NaN when m2 <= (eps * mean)**2), without their per-call wrapper
    overhead (about 0.4 ms for 1,000 values, 10x the arithmetic). Agrees with scipy to round-off.
    NumPy scalars under ``errstate`` keep scipy's NaN (not an exception) on overflow or underflow.
    """
    mean = r.mean()
    d = r - mean
    m2, m3, m4 = np.mean(d ** 2), np.mean(d ** 3), np.mean(d ** 4)
    with np.errstate(all="ignore"):
        if m2 <= (np.finfo(m2.dtype).eps * mean) ** 2:
            return float("nan"), float("nan")
        return float(m3 / m2 ** 1.5), float(m4 / m2 ** 2.0)


def _denom_sq(sr: float, skew: float, kurt: float) -> float:
    return 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr


class SharpeSE(Protocol):
    """Standard error of a per-period Sharpe estimate: the extension point of PSR and DSR.

    ``se(sr, T, skew, kurt)`` returns the standard error of the estimated Sharpe ratio ``sr`` from
    ``T`` observations with the given skewness and (non-excess) kurtosis, or NaN when it is not
    defined (T < 2, non-finite inputs, non-positive variance). ``psr``/``dsr`` divide the distance
    from the benchmark by it, so a model that accounts for serial correlation plugs in here
    without touching the verdict machinery.
    """

    def se(self, sr: float, T: int, skew: float, kurt: float) -> float: ...


class IIDSharpeSE:
    """Bailey and Lopez de Prado (2012): sqrt((1 - g3 SR + (g4-1)/4 SR^2) / (T-1)).

    Assumes serially independent returns, with skewness and kurtosis corrections. This is the only
    model in 0.3.0 and the one the verdict uses. An autocorrelation-aware model (for example the
    AR(1) adjustment of Lo 2002, or HAC / block bootstrap) is future work, to be validated against a
    published example before it may be offered; ``Evidence`` already reports the autocorrelation
    measure of the best trial as a diagnostic.
    """

    def se(self, sr: float, T: int, skew: float, kurt: float) -> float:
        if not (math.isfinite(sr) and math.isfinite(skew) and math.isfinite(kurt)):
            return float("nan")
        d = _denom_sq(sr, skew, kurt)
        if T < 2 or not d > 0:
            return float("nan")
        return math.sqrt(d) / math.sqrt(T - 1)


IID_SE = IIDSharpeSE()


def psr(sr: float, T: int, skew: float, kurt: float, sr_benchmark: float = 0.0,
        se_model: SharpeSE = IID_SE) -> float:
    """Probabilistic Sharpe ratio (Bailey & Lopez de Prado 2012).

    PSR(SR*) = Phi((SR - SR*) / SE), with SE from ``se_model`` (default: iid,
    sqrt((1 - g3 SR + (g4-1)/4 SR^2) / (T-1)); kurt is non-excess). Returns NaN if the standard
    error is undefined: T < 2, sr, skew or kurt not finite, or a non-positive variance term.
    """
    se = se_model.se(sr, T, skew, kurt)
    if not math.isfinite(se) or not se > 0:
        return float("nan")
    return float(_st.norm.cdf((sr - sr_benchmark) / se))


def expected_max_sharpe(n_trials: float, var_sharpe: float) -> float:
    """SR0 = sqrt(V) ((1-g) Phi^-1(1-1/N) + g Phi^-1(1-1/(N e))). 0.0 for N == 1 or V == 0.
    Raises ValueError if n_trials is not a finite number >= 1 or var_sharpe < 0; NaN if
    var_sharpe is NaN or inf."""
    if n_trials is None or isinstance(n_trials, bool) or not math.isfinite(n_trials) or n_trials < 1:
        raise ValueError(f"n_trials must be a finite number >= 1, got {n_trials!r}")
    if var_sharpe < 0:
        raise ValueError(f"var_sharpe must be >= 0, got {var_sharpe!r}")
    if not math.isfinite(var_sharpe):
        return float("nan")
    if n_trials == 1 or var_sharpe == 0:
        return 0.0
    n = float(n_trials)
    g = EULER_GAMMA
    return float(
        math.sqrt(var_sharpe)
        * ((1 - g) * _st.norm.ppf(1 - 1 / n) + g * _st.norm.ppf(1 - 1 / (n * math.e)))
    )


def dsr(sr: float, T: int, skew: float, kurt: float, n_trials: float, var_sharpe: float,
        se_model: SharpeSE = IID_SE) -> float:
    """Deflated Sharpe ratio = PSR with benchmark SR0(n_trials, var_sharpe)."""
    return psr(sr, T, skew, kurt, expected_max_sharpe(n_trials, var_sharpe), se_model)


def mintrl(sr: float, skew: float, kurt: float, sr_benchmark: float = 0.0, alpha: float = 0.05) -> float:
    """Minimum track record length in periods:
    1 + (1 - g3 SR + (g4-1)/4 SR^2) (Z_alpha / (SR - SR*))^2. inf if SR <= SR*.
    Raises ValueError unless 0 < alpha < 1; NaN if sr, skew or kurt is not finite."""
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}")
    if not (math.isfinite(sr) and math.isfinite(skew) and math.isfinite(kurt)):
        return float("nan")
    if sr <= sr_benchmark:
        return float("inf")
    d = _denom_sq(sr, skew, kurt)
    if not d > 0:
        return float("nan")
    z = _st.norm.ppf(1 - alpha)
    return float(1.0 + d * (z / (sr - sr_benchmark)) ** 2)


def _expanding_variance(s: np.ndarray) -> np.ndarray:
    """Expanding ddof=1 variance of the finite entries of s (NaN = ignored); 0 while fewer than
    2 finite values or while all finite values so far are equal. O(n) via shifted cumulative sums."""
    fin = ~np.isnan(s)
    cnt = np.cumsum(fin)
    x = np.where(fin, s, 0.0)
    if fin.any():
        x = np.where(fin, x - s[fin].mean(), 0.0)  # shift: limits cancellation in sum of squares
    c1 = np.cumsum(x)
    c2 = np.cumsum(x * x)
    with np.errstate(divide="ignore", invalid="ignore"):
        v = (c2 - c1 * c1 / cnt) / (cnt - 1)
    v = np.where(cnt >= 2, np.maximum(v, 0.0), 0.0)
    with np.errstate(invalid="ignore"):
        const = np.fmax.accumulate(s) == np.fmin.accumulate(s)
    return np.where(const, 0.0, v)


def running_curve(
    sharpes_in_order,
    var_sharpe_fn_or_value: None | float | Callable[[np.ndarray], float] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Running best Sharpe and running SR0(N) for N=1..n.

    var_sharpe_fn_or_value: None -> expanding variance of Sharpes seen so far
    (ddof=1, 0 for N<2); float -> fixed V; callable(prefix_array) -> V.
    Returns (running_best, running_sr0), each of length n. Raises ValueError if the input is
    not 1-D. A NaN or inf Sharpe is a failed trial: it still counts toward N but is ignored by
    the running best and the variance (running_best is NaN until the first finite Sharpe).
    """
    s = np.asarray(sharpes_in_order, dtype=float)
    if s.ndim != 1:
        raise ValueError(f"sharpes_in_order must be 1-D, got shape {s.shape}")
    s = np.where(np.isfinite(s), s, np.nan)
    n = s.size
    best = np.fmax.accumulate(s) if n else s.copy()
    sr0 = np.zeros(n)
    if n == 0:
        return best, sr0
    if var_sharpe_fn_or_value is None:
        v = _expanding_variance(s)
    elif callable(var_sharpe_fn_or_value):
        v = np.array([float(var_sharpe_fn_or_value(s[: i + 1])) for i in range(n)])
    else:
        v = np.full(n, float(var_sharpe_fn_or_value))
    N = np.arange(1, n + 1, dtype=float)
    ok = np.isfinite(v) & (v > 0) & (N > 1)
    if ok.any():
        g = EULER_GAMMA
        Nk = N[ok]
        z = (1 - g) * _st.norm.ppf(1 - 1 / Nk) + g * _st.norm.ppf(1 - 1 / (Nk * math.e))
        sr0[ok] = np.sqrt(v[ok]) * z
    # negative / NaN / inf variances: defer to the scalar function for its raise / NaN semantics
    for i in np.flatnonzero(~np.isfinite(v) | (v < 0)):
        sr0[i] = expected_max_sharpe(int(i) + 1, float(v[i]))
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
    significant than it is. Same definition as ``benchmarks/research/correlated_grid_fp.py`` (q = 20).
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
