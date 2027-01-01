"""ONC reference port vs. honestsweep's simplified clustering, on block-correlated data with known K.

Paper: Lopez de Prado & Lewis (2019), SSRN 3167017, Section 9 (Monte Carlo on block correlation
matrices) and Appendix A.1-A.3. The data generator mirrors getCovSub/randomBlockCorr in spirit
(shared factor per block + idiosyncratic noise); it is not a line-by-line copy.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from honestsweep.stats.effective_n import effective_n_clustering, effective_n_fallback

# The reference port lives in benchmarks/ (not part of the package).
_spec = importlib.util.spec_from_file_location(
    "onc_reference", Path(__file__).resolve().parents[1] / "benchmarks" / "onc_reference.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
onc_clusters = _mod.onc_clusters


def block_returns(k, size, T=600, noise=0.5, seed=0):
    rng = np.random.default_rng(seed)
    cols, truth = [], []
    for b in range(k):
        f = rng.standard_normal((T, 1))
        cols.append(f + noise * rng.standard_normal((T, size)))
        truth += [b] * size
    return np.hstack(cols), np.array(truth)


def same_partition(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return len({(x, y) for x, y in zip(a, b)}) == len(set(a)) == len(set(b))


@pytest.mark.parametrize("k,size,seed", [(3, 8, 0), (5, 6, 1), (8, 5, 2)])
def test_onc_recovers_known_block_count(k, size, seed):
    X, truth = block_returns(k, size, seed=seed)
    n, lab = onc_clusters(X, n_init=3, seed=seed)
    assert n == k
    assert same_partition(lab, truth)


@pytest.mark.parametrize("k,size,seed", [(3, 8, 0), (5, 6, 1), (8, 5, 2)])
def test_simplified_clustering_agrees_on_clean_blocks(k, size, seed):
    X, truth = block_returns(k, size, seed=seed)
    n, lab, _ = effective_n_clustering(X, seed=seed)
    n_onc, _ = onc_clusters(X, n_init=3, seed=seed)
    assert n == n_onc == k
    assert same_partition(lab, truth)


def test_fallback_formula_is_not_the_cluster_count():
    # rho_bar-based formula is a different estimator and overshoots on heterogeneous blocks
    X, _ = block_returns(4, 10, seed=3)
    assert effective_n_fallback(X) > 4


def test_onc_accepts_correlation_matrix_and_is_deterministic():
    X, _ = block_returns(3, 6, seed=4)
    c = np.corrcoef(X, rowvar=False)
    assert onc_clusters(c, n_init=2, seed=7)[0] == 3
    a, b = onc_clusters(c, n_init=2, seed=7), onc_clusters(c, n_init=2, seed=7)
    assert a[0] == b[0] and (a[1] == b[1]).all()


def test_onc_tiny_inputs():
    assert onc_clusters(np.random.default_rng(0).standard_normal((50, 2)))[0] == 1
    n, lab = onc_clusters(np.eye(4))
    assert len(lab) == 4 and 1 <= n <= 4


def test_onc_singleton_cluster_does_not_break_refinement():
    # an independent outlier series tends to form a singleton cluster (NaN t-stat); the
    # recursion must skip it like pandas does rather than propagate NaN, and still find blocks
    X, _ = block_returns(3, 6, seed=5)
    X = np.hstack([X, np.random.default_rng(9).standard_normal((X.shape[0], 1))])
    n, lab = onc_clusters(X, n_init=3, seed=1)
    assert len(lab) == X.shape[1] and 3 <= n <= 5
