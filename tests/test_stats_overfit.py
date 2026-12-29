import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from honestsweep.stats import (
    cluster_representatives,
    cscv,
    dsr,
    effective_n_clustering,
    effective_n_fallback,
    moments,
    psr,
    sharpe,
)


def _noise(T=640, N=120, seed=0):
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.01, size=(T, N)))


def test_null_pbo_high_and_dsr_low():
    pbos, dsrs, naive = [], [], []
    for seed in range(5):
        df = _noise(seed=seed)
        res = cscv(df, S=16)
        pbos.append(res.pbo)
        srs = np.array([sharpe(df[c]) for c in df])
        b = int(srs.argmax())
        sk, ku = moments(df[b])
        naive.append(psr(srs[b], len(df), sk, ku))
        dsrs.append(dsr(srs[b], len(df), sk, ku, df.shape[1], srs.var(ddof=1)))
    print("null PBO:", pbos, "null DSR:", dsrs)
    assert np.mean(pbos) > 0.3
    # Best-of-N noise sits near the SR0 threshold, so DSR hovers around 0.5 (never near 1),
    # while the naive PSR(0) of the same best Sharpe is ~1.
    assert np.mean(dsrs) < 0.65 and max(dsrs) < 0.9
    assert min(naive) > 0.95


def test_planted_signal_pbo_low():
    rng = np.random.default_rng(1)
    X = rng.normal(0, 0.01, size=(640, 100))
    X[:, 7] += 0.004  # persistent edge, per-period SR ~0.4
    res = cscv(pd.DataFrame(X), S=16)
    print("planted PBO:", res.pbo)
    assert res.pbo < 0.1
    assert res.oos_sharpe.mean() > 0


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10_000), st.integers(2, 30), st.sampled_from([4, 6, 8, 10]))
def test_pbo_in_unit_interval(seed, N, S):
    X = np.random.default_rng(seed).normal(size=(120, N))
    r = cscv(X, S=S, max_combinations=50, seed=seed)
    assert 0.0 <= r.pbo <= 1.0
    assert len(r.logits) == len(r.is_sharpe) == len(r.oos_sharpe) == r.n_combinations


def test_cscv_mechanics():
    X = np.random.default_rng(0).normal(size=(40, 5))
    r = cscv(X, S=16)  # T too small: reduced to S=20? no, 40//16=2 ok
    assert r.n_combinations == 12870 or r.n_combinations == 5000
    r = cscv(X, S=16, max_combinations=100)
    assert r.n_combinations == 100
    r = cscv(X[:10], S=16)
    assert r.S == 4 and r.n_combinations == 6
    with pytest.raises(ValueError):
        cscv(X, S=5)


def test_cscv_perfect_persistence():
    # config 0 dominates everywhere -> always best IS and best OOS -> omega = N/(N+1) > .5
    X = np.random.default_rng(0).normal(0, 0.01, size=(160, 10))
    X[:, 0] += 0.02
    r = cscv(X, S=8)
    assert r.pbo == 0.0 and (r.logits > 0).all()


def test_effective_n_fallback():
    N = 10
    c = np.full((N, N), 0.5); np.fill_diagonal(c, 1.0)
    assert effective_n_fallback(c) == pytest.approx(0.5 + 0.5 * N)
    assert effective_n_fallback(np.eye(N)) == pytest.approx(N)
    base = np.random.default_rng(0).normal(size=(200, 1))
    assert effective_n_fallback(np.tile(base, (1, 6))) == pytest.approx(1.0)
    assert 1 <= effective_n_fallback(_noise(200, 8)) <= 8


def test_clustering_recovers_groups():
    rng = np.random.default_rng(0)
    T, k, per = 500, 4, 8
    cols = []
    for g in range(k):
        f = rng.normal(size=T)
        cols += [f + 0.3 * rng.normal(size=T) for _ in range(per)]
    df = pd.DataFrame(np.column_stack(cols))
    n, labels, order = effective_n_clustering(df)
    assert n == k
    for g in range(k):
        assert len(set(labels[g * per:(g + 1) * per])) == 1
    assert sorted(order) == list(range(k * per))
    reps = cluster_representatives(df, labels)
    assert reps.shape == (T, k)


def test_clustering_edge_cases():
    base = np.random.default_rng(0).normal(size=(100, 1))
    X = base + 0.01 * np.random.default_rng(1).normal(size=(100, 6))
    assert effective_n_clustering(X)[0] == 1
    assert effective_n_clustering(np.zeros((50, 2)))[0] == 1
    n, lab, _ = effective_n_clustering(_noise(100, 60), max_trials=20)  # sampled path
    assert len(lab) == 60 and n >= 1
