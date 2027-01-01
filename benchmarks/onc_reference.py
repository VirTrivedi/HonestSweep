"""Reference port of the ONC clustering of Lopez de Prado & Lewis (2019), Appendix A.1-A.2.

Lives in benchmarks/, not in the package: `honest()` does not use it. It is kept only so
tests/test_onc_reference.py can compare it with `honestsweep.stats.effective_n_clustering`
(see docs/statistics.md, "Effective number of trials").
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

from honestsweep.stats.effective_n import _corr, _is_corr_matrix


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

    Not used by honest(); kept to compare against `effective_n_clustering`. Differences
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
