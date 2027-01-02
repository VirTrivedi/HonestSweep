"""Effective number of trials: simple fallback and ONC-style clustering."""
from __future__ import annotations

import contextlib
import io
import threading
import warnings

import numpy as np
import pandas as pd

from .core import CONST_REL_TOL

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


_TIE_TOL = 1e-12  # correlations this close are re-decided with np.corrcoef (matmul rounding is ~1e-16)
_BLOCK_COLS = 2048  # columns standardised at a time: bounds temporaries to T x 2048 floats


def _standardised(block: np.ndarray):
    """Unit-norm centred columns of ``block`` (T x m), the mask of columns that have one, and the mask
    of columns that are constant up to round-off but not all zeros (see ``_assign_to_reps``).
    A column is usable when it has no NaN and a non-zero spread (else its correlations are undefined)."""
    T = block.shape[0]
    nan = np.isnan(block).any(axis=0)
    ok = ~nan
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        xm = block - block.mean(axis=0)
        ss = np.einsum("ij,ij->j", xm, xm)
        ok &= np.isfinite(ss) & (ss > 0)
        z = xm / np.sqrt(ss)
        rms = np.sqrt(np.einsum("ij,ij->j", block, block) / T)
        flat = ~nan & (rms > 0) & (np.ptp(block, axis=0) <= CONST_REL_TOL * rms)
    z[:, ~ok] = 0.0  # unusable columns contribute nothing (and carry no NaN into the products)
    return z, ok, flat


def _mean_offdiag_corr(a: np.ndarray) -> float:
    """Mean off-diagonal entry of the matrix ``_corr(a)`` (a: T x N, N >= 2), in O(T*N) time and
    O(T*block) memory instead of forming the N x N matrix.

    With unit-norm centred columns z_j, sum_jk corr_jk = |sum_j z_j|^2, so the off-diagonal sum is
    |sum_j z_j|^2 - n_usable. The conventions of ``_corr`` are kept: a column with a NaN or a
    zero-variance column correlates 0 with everything else, except that two constant columns
    (``nanstd == 0``) correlate 1; the diagonal is 1.
    """
    T, n = a.shape
    const = np.nanstd(a, axis=0) == 0  # same test as _corr
    total = np.zeros(T)
    n_use = 0
    for lo in range(0, n, _BLOCK_COLS):
        z, ok, _ = _standardised(a[:, lo:lo + _BLOCK_COLS])
        ok &= ~const[lo:lo + _BLOCK_COLS]
        if ok.any():
            total += z[:, ok].sum(axis=1)
            n_use += int(ok.sum())
    m = int(const.sum())
    off = float(total @ total) - n_use + m * (m - 1)
    return off / (n * (n - 1))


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
    if is_corr:
        n = a.shape[0]
        rho = (a.sum() - np.trace(a)) / (n * (n - 1))
    else:
        n = a.shape[1]
        if n < 2:
            return 1.0
        rho = _mean_offdiag_corr(a)
    return float(np.clip(rho + (1 - rho) * n, 1.0, n))


def _corr_with_reps(x: np.ndarray, reps: np.ndarray) -> list[float]:
    """Correlation of one column with every representative by ``np.corrcoef``; NaN (undefined) -> -2."""
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = [np.corrcoef(x, reps[:, j])[0, 1] for j in range(reps.shape[1])]
    return np.nan_to_num(cc, nan=-2.0).tolist()


def _assign_to_reps(cols: np.ndarray, reps: np.ndarray) -> np.ndarray:
    """For each column of ``cols`` (T x m), the index of the column of ``reps`` (T x k) it correlates
    with most (first on ties). A column with a NaN or no spread correlates with nothing (-2 for all),
    so it goes to representative 0, as does a representative like that for every column (-2).

    One matrix product per block of columns. The rare non-zero columns (or representatives) that are
    constant have a correlation that is decided by how their mean rounds (``np.corrcoef`` sums a
    contiguous column pairwise, the block product does not); those few are computed with
    ``np.corrcoef`` per pair, as before, so the label is unchanged. So are columns whose two best
    correlations are within ``_TIE_TOL`` (exact duplicates split over identical clusters), whose
    first-on-ties choice would otherwise depend on matmul rounding."""
    zr, rok, rflat = _standardised(reps)
    out = np.empty(cols.shape[1], dtype=int)
    for lo in range(0, cols.shape[1], _BLOCK_COLS):
        block = cols[:, lo:lo + _BLOCK_COLS]
        z, ok, flat = _standardised(block)
        c = z.T @ zr
        c[~ok, :] = -2.0
        c[:, ~rok] = -2.0
        np.nan_to_num(c, copy=False, nan=-2.0)
        for i in np.flatnonzero(flat):
            c[i, :] = _corr_with_reps(block[:, i], reps)
        for j in np.flatnonzero(rflat):
            for i in np.flatnonzero(~flat):
                c[i, j] = _corr_with_reps(block[:, i], reps[:, [j]])[0]
        if c.shape[1] > 1:  # a tie (or near tie) between representatives is decided by rounding: recompute
            top2 = np.partition(c, -2, axis=1)[:, -2:]
            for i in np.flatnonzero((top2[:, 1] - top2[:, 0] <= _TIE_TOL) & (top2[:, 1] > -2.0) & ~flat):
                c[i, :] = _corr_with_reps(block[:, i], reps)
        out[lo:lo + _BLOCK_COLS] = c.argmax(axis=1)
    return out


_limit_lock = threading.Lock()  # threadpoolctl saves and restores the limit: two overlapping contexts could restore out of order


_PRECOMPUTE_MAX = 3000  # 3000^2 floats = 72 MB; below scikit-learn's single-chunk limit for the distance matrix


@contextlib.contextmanager
def _one_openmp_thread():
    """Run the body with the calling thread's OpenMP pool limited to one thread, then restore it.

    threadpoolctl is a scikit-learn requirement (>=2.0.0 at scikit-learn 1.1.3), so it adds no
    dependency. The limit only changes how many threads do the work, never the result, so if
    threadpoolctl cannot be used (an old release that cannot read the BLAS of this build) the body
    simply runs unlimited."""
    from threadpoolctl import threadpool_limits
    # On runtimes where the OpenMP thread count is process-wide, overlapping save/restore pairs would
    # leave the limit on for the rest of the process, so the limited region is serialised. The lock is
    # released by the ``with`` on every exit, and nothing inside takes another lock.
    with _limit_lock:
        try:
            limit = threadpool_limits(limits=1, user_api="openmp")
        except Exception:  # noqa: BLE001
            limit = None
        if limit is None:
            yield
        else:
            with limit:
                yield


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
    """ONC-style approximation (NOT the published ONC; see `benchmarks/onc_reference.py` and docs/statistics.md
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
    from sklearn.cluster import KMeans  # lazy: sklearn is slow to import
    from sklearn.metrics import pairwise_distances, silhouette_score

    _prime_cpu_count()
    kmax = min(m - 1, max(2, m // 2), 50)
    best_k, best_s, best_lab = 1, -np.inf, np.zeros(m, dtype=int)
    # The silhouette of every k is computed from the same Euclidean distances between the rows of D:
    # compute them once (the value is the one silhouette_score gets for itself: one chunk, same
    # routine) instead of 49 times. Only while they fit one chunk and a modest amount of memory.
    E = pairwise_distances(D) if m <= _PRECOMPUTE_MAX else None
    # KMeans runs on OpenMP threads, which on matrices this small cost far more CPU (spinning) than they save;
    # one thread gives the same labels.
    with _one_openmp_thread():
        for k in range(2, kmax + 1):
            lab = KMeans(n_clusters=k, n_init=3, random_state=seed).fit_predict(D)
            if len(set(lab)) < 2:
                continue
            s = silhouette_score(D, lab) if E is None else silhouette_score(E, lab, metric="precomputed")
            if s > best_s:
                best_k, best_s, best_lab = k, s, lab
    if best_s == -np.inf:
        return 1, ones, np.arange(N)
    labels = np.zeros(N, dtype=int)
    labels[idx] = best_lab
    rest = np.setdiff1d(np.arange(N), idx)
    if rest.size:
        Xs = X[:, idx]
        reps = np.column_stack([Xs[:, best_lab == j].mean(axis=1) for j in range(best_k)])
        labels[rest] = _assign_to_reps(X[:, rest], reps)
    # relabel to contiguous 0..k-1 in case a cluster ended up empty
    _, labels = np.unique(labels, return_inverse=True)
    order = np.argsort(labels, kind="stable")
    return int(labels.max() + 1), labels, order


def cluster_representatives(returns_df, labels) -> pd.DataFrame:
    """Equal-weight mean return series per cluster (T x n_clusters, columns = labels)."""
    df = returns_df if isinstance(returns_df, pd.DataFrame) else pd.DataFrame(np.asarray(returns_df))
    lab = np.asarray(labels)
    if lab.ndim != 1 or lab.shape[0] != df.shape[1]:
        raise ValueError(f"labels must be 1-D with one entry per column ({df.shape[1]}), got shape {lab.shape}")
    out = {int(l): df.loc[:, lab == l].mean(axis=1) for l in np.unique(lab)}
    return pd.DataFrame(out, index=df.index)
