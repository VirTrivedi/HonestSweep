"""Effective number of trials: simple fallback and ONC-style clustering."""
from __future__ import annotations

import contextlib
import io
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score

HIGH_CORR = 0.95  # if every pairwise correlation exceeds this, call it one cluster


def _is_corr_matrix(a: np.ndarray) -> bool:
    return (
        a.ndim == 2 and a.shape[0] == a.shape[1] and a.shape[0] > 1
        and np.allclose(np.diag(a), 1.0) and np.allclose(a, a.T, equal_nan=True)
    )


def _corr(returns_df) -> np.ndarray:
    a = np.asarray(returns_df, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(a, rowvar=False)
    c = np.atleast_2d(c)
    const = np.nanstd(a, axis=0) == 0 if a.ndim == 2 else np.zeros(0, dtype=bool)
    if const.any():
        # a constant column has undefined correlation: treat two constants as identical
        # (rho=1) and a constant vs anything else as uncorrelated (rho=0)
        both = np.outer(const, const)
        c = np.where(both, 1.0, c)
    c = np.nan_to_num(c, nan=0.0)
    np.fill_diagonal(c, 1.0)
    return np.clip(c, -1.0, 1.0)


def effective_n_fallback(corr_matrix_or_returns_df) -> float:
    """Simple N_eff = rho_bar + (1 - rho_bar) * N, rho_bar = mean off-diagonal correlation,
    clipped to [1, N].

    Source: Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", Appendix A.3,
    Eq. (8) (equal-weighted average correlation) and Eq. (9) (N_hat = rho_hat + (1 - rho_hat) M,
    an interpolation between N = 1 at rho = 1 and N = M at rho = 0). The paper does not clip;
    we clip to [1, N] because a negative rho_bar can push the raw value above N. Input is a
    square symmetric unit-diagonal matrix (treated as a correlation matrix) or a T x N
    returns frame/array.

    Raises ValueError if the input is not 2-D. Returns NaN for bad data: a returns matrix with
    fewer than 2 rows or any +-inf value. One column gives 1.0.
    """
    a = np.asarray(corr_matrix_or_returns_df, dtype=float)
    if a.ndim != 2:
        raise ValueError(f"input must be 2-D (T x N returns or an N x N correlation matrix), got shape {a.shape}")
    is_corr = _is_corr_matrix(a)
    if np.isinf(a).any() or (not is_corr and a.shape[0] < 2):
        return float("nan")
    c = a if is_corr else _corr(a)
    n = c.shape[0]
    if n < 2:
        return 1.0
    rho = (c.sum() - np.trace(c)) / (n * (n - 1))
    return float(np.clip(rho + (1 - rho) * n, 1.0, n))


def _prime_cpu_count() -> None:
    """Probe the physical core count once, silently.

    scikit-learn's KMeans asks joblib/loky for the physical core count, which shells
    out to ``sysctl`` (macOS) / ``lscpu`` etc. If that tool is not on PATH (sandboxed
    shells, minimal containers) loky emits a UserWarning plus a traceback dump on
    stderr. loky caches the outcome, so probing here, with only that probe muted,
    keeps the noise out. The value used by KMeans is unchanged (same fallback to
    logical cores), so clustering results are identical.
    """
    from joblib import cpu_count  # a scikit-learn dependency

    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter("ignore")
        cpu_count(only_physical_cores=True)


def effective_n_clustering(returns_df, max_trials: int = 2000, seed: int = 0):
    """ONC-style approximation (NOT the published ONC; see `onc_clusters` and docs/statistics.md
    for the differences). Returns (n_clusters, labels, order).

    Correlation distance d = sqrt((1 - rho)/2); KMeans on the rows of the distance
    matrix for k = 2..min(N-1, max(2, N//2), 50), best k by silhouette. One cluster if
    N < 3 or all pairwise correlations > 0.95. If N > max_trials, clustering is fit on a
    seeded random sample of columns; the rest are assigned to the cluster whose
    equal-weight mean series they correlate with most. labels: int array length N
    (0..k-1); order: column positions sorted by cluster label.

    Raises ValueError if the input is not 2-D or max_trials < 1. +-inf values are treated as
    missing (their correlations count as 0).
    """
    X = np.asarray(returns_df, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"returns_df must be 2-D (T x N), got shape {X.shape}")
    if isinstance(max_trials, bool) or not isinstance(max_trials, (int, np.integer)) or max_trials < 1:
        raise ValueError(f"max_trials must be a positive integer, got {max_trials!r}")
    X = np.where(np.isinf(X), np.nan, X)
    N = X.shape[1]
    ones = np.zeros(N, dtype=int)
    if N < 3:
        return 1, ones, np.arange(N)
    rng = np.random.default_rng(seed)
    if N > max_trials:
        idx = np.sort(rng.choice(N, size=max_trials, replace=False))
    else:
        idx = np.arange(N)
    c = _corr(X[:, idx])
    m = len(idx)
    off = c[~np.eye(m, dtype=bool)]
    if off.min() > HIGH_CORR:
        return 1, ones, np.arange(N)
    D = np.sqrt(np.clip((1 - c) / 2, 0, None))
    _prime_cpu_count()
    kmax = min(m - 1, max(2, m // 2), 50)
    best_k, best_s, best_lab = 1, -np.inf, np.zeros(m, dtype=int)
    for k in range(2, kmax + 1):
        lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(D)
        if len(set(lab)) < 2:
            continue
        s = silhouette_score(D, lab)
        if s > best_s:
            best_k, best_s, best_lab = k, s, lab
    if best_s == -np.inf:
        return 1, ones, np.arange(N)
    labels = np.zeros(N, dtype=int)
    labels[idx] = best_lab
    rest = np.setdiff1d(np.arange(N), idx)
    if rest.size:
        reps = np.column_stack([X[:, idx][:, best_lab == j].mean(axis=1) for j in range(best_k)])
        for i in rest:
            with np.errstate(invalid="ignore", divide="ignore"):
                cc = [np.corrcoef(X[:, i], reps[:, j])[0, 1] for j in range(best_k)]
            labels[i] = int(np.nanargmax(np.nan_to_num(cc, nan=-2.0)))
    # relabel to contiguous 0..k-1 in case a cluster ended up empty
    _, labels = np.unique(labels, return_inverse=True)
    order = np.argsort(labels, kind="stable")
    return int(labels.max() + 1), labels, order


def _onc_dist(corr: np.ndarray) -> np.ndarray:
    return np.sqrt(np.clip((1.0 - np.nan_to_num(corr, nan=0.0)) / 2.0, 0.0, None))


def _tstat(x: np.ndarray) -> float:
    """mean/std with pandas semantics (ddof=1); NaN for fewer than 2 values, inf if std is 0."""
    if len(x) < 2:
        return float("nan")
    sd = float(np.std(x, ddof=1))
    m = float(np.mean(x))
    return float("inf") if sd == 0 and m > 0 else (float("nan") if sd == 0 else m / sd)


def _onc_base(corr: np.ndarray, max_k: int, n_init: int, seed: int):
    """Port of Snippet 1 (clusterKMeansBase): best of n_init x k=2..max_k by silhouette t-stat."""
    dist = _onc_dist(corr)
    n = dist.shape[0]
    best_stat, best_lab, best_silh = np.nan, None, None
    for init in range(n_init):
        for k in range(2, min(max_k, n - 1) + 1):
            lab = KMeans(n_clusters=k, n_init=1, random_state=seed * 100003 + init * 1009 + k).fit(dist).labels_
            if len(np.unique(lab)) < 2:
                continue
            silh = silhouette_samples(dist, lab)
            sd = silh.std(ddof=1)
            stat = silh.mean() / sd if sd > 0 else (np.inf if silh.mean() > 0 else np.nan)
            if best_lab is None or np.isnan(best_stat) or stat > best_stat:
                best_stat, best_lab, best_silh = stat, lab, silh
    if best_lab is None:
        return np.zeros(n, dtype=int), np.zeros(n)
    return best_lab, best_silh


def _onc_top(corr: np.ndarray, n_init: int, seed: int):
    """Port of Snippet 2 (clusterKMeansTop): recursively re-cluster below-average clusters."""
    n = corr.shape[0]
    lab, silh = _onc_base(corr, n - 1, n_init, seed)
    ids = np.unique(lab)
    if len(ids) < 2:
        return lab, silh
    tstats = {int(i): _tstat(silh[lab == i]) for i in ids}
    vals = np.array(list(tstats.values()), dtype=float)
    if np.isnan(vals).all():
        return lab, silh
    mean_t = float(np.nanmean(vals))  # pandas semantics: singleton (NaN) clusters are skipped
    redo = [i for i in tstats if tstats[i] < mean_t]
    if len(redo) <= 1:
        return lab, silh
    keys = np.flatnonzero(np.isin(lab, redo))
    if len(keys) < 3:
        return lab, silh
    mean_redo = float(np.nanmean([tstats[i] for i in redo])) if not np.isnan([tstats[i] for i in redo]).all() else float("nan")
    lab2, _ = _onc_top(corr[np.ix_(keys, keys)], n_init, seed)
    new = lab.copy()
    nxt = int(lab.max()) + 1
    for j in np.unique(lab2):  # keep accepted clusters, append the re-clustered ones
        new[keys[lab2 == j]] = nxt
        nxt += 1
    _, new = np.unique(new, return_inverse=True)
    if len(np.unique(new)) < 2:
        return lab, silh
    new_silh = silhouette_samples(_onc_dist(corr), new)
    nt = np.array([_tstat(new_silh[new == i]) for i in np.unique(new)], dtype=float)
    # compares the mean over ALL new clusters with the mean over the redone old ones
    # (NaN singleton clusters skipped, as pandas does); an undefined comparison keeps the base.
    new_t = float(np.nanmean(nt)) if not np.isnan(nt).all() else float("nan")
    if np.isnan(new_t) or np.isnan(mean_redo) or new_t <= mean_redo:
        return lab, silh
    return new, new_silh


def onc_clusters(corr_or_returns, n_init: int = 10, seed: int = 0):
    """Reference port of the ONC algorithm of Lopez de Prado & Lewis (2019), Appendix A.1-A.2.

    Not used by honest(); provided to compare against `effective_n_clustering`. Differences
    from that function: quality is the silhouette t-value mean/std (not the mean silhouette),
    k runs 2..N-1 with `n_init` restarts per k (single-init KMeans each), and below-average
    clusters are re-clustered recursively and kept only if the quality improves. Distance is
    d = sqrt((1 - rho)/2) with KMeans on its rows (the paper's "distance of distances").
    Input: a T x N returns array/frame or a square unit-diagonal correlation matrix.
    Returns (n_clusters, labels) with labels 0..k-1. Cost grows roughly as N * n_init
    KMeans fits, so use it on modest N (a few hundred at most).
    """
    a = np.asarray(corr_or_returns, dtype=float)
    c = a if _is_corr_matrix(a) else _corr(a)
    n = c.shape[0]
    if n < 3:
        return 1, np.zeros(n, dtype=int)
    lab, _ = _onc_top(c, n_init, seed)
    _, lab = np.unique(lab, return_inverse=True)
    return int(lab.max() + 1), lab


def cluster_representatives(returns_df, labels) -> pd.DataFrame:
    """Equal-weight mean return series per cluster (T x n_clusters, columns = labels)."""
    df = returns_df if isinstance(returns_df, pd.DataFrame) else pd.DataFrame(np.asarray(returns_df))
    lab = np.asarray(labels)
    if lab.ndim != 1 or lab.shape[0] != df.shape[1]:
        raise ValueError(f"labels must be 1-D with one entry per column ({df.shape[1]}), got shape {lab.shape}")
    out = {int(l): df.loc[:, lab == l].mean(axis=1) for l in np.unique(lab)}
    return pd.DataFrame(out, index=df.index)
