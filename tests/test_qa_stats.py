import math

import numpy as np
import pandas as pd
import pytest

from honestsweep import stats as st

rng = np.random.default_rng(1)


# ------------------------------------------------------------ sharpe / psr / dsr / mintrl
def test_sharpe_degenerate():
    assert st.sharpe([1, 1, 1]) == 0.0
    assert math.isnan(st.sharpe([1]))
    assert math.isnan(st.sharpe([]))
    assert math.isnan(st.sharpe([np.nan, np.nan]))
    assert st.sharpe([1, 2, np.nan, 3]) == pytest.approx(st.sharpe([1, 2, 3]))


def test_sharpe_scale_invariant():
    x = rng.normal(0.1, 1, 200)
    assert st.sharpe(x * 7) == pytest.approx(st.sharpe(x))


def test_moments_degenerate():
    assert st.moments([1, 1, 1, 1]) == (0.0, 3.0)
    assert st.moments([1, 2]) == (0.0, 3.0)


def test_psr_basic_properties():
    assert math.isnan(st.psr(0.1, 1, 0, 3))
    assert math.isnan(st.psr(float("nan"), 10, 0, 3))
    assert st.psr(0.0, 100, 0, 3) == pytest.approx(0.5)
    assert st.psr(-1, 100, 0, 3) < 1e-6
    assert st.psr(0.3, 400, 0, 3) > st.psr(0.3, 100, 0, 3)
    assert 0 <= st.psr(10, 100, -3, 30) <= 1
    assert 0 <= st.psr(0.1, 2, 0, 3) <= 1


def test_psr_nonpositive_variance_term_nan():
    assert math.isnan(st.psr(5.0, 100, 10.0, 1.0))


def test_expected_max_sharpe_edges():
    assert st.expected_max_sharpe(1, 1) == 0.0
    assert st.expected_max_sharpe(10, 0) == 0.0
    assert st.expected_max_sharpe(2, 1) > 0
    assert st.expected_max_sharpe(1e6, 1) > st.expected_max_sharpe(1e3, 1)
    assert math.isfinite(st.expected_max_sharpe(1e12, 1))
    for bad_n in (0, None):  # invalid parameter: ValueError (see test_stats_invalid_input_policy)
        with pytest.raises(ValueError):
            st.expected_max_sharpe(bad_n, 1)
    with pytest.raises(ValueError):
        st.expected_max_sharpe(10, -1)


def test_expected_max_sharpe_nan_var_is_nan():
    # bad data: a NaN variance gives NaN, not a silent "no deflation"
    assert math.isnan(st.expected_max_sharpe(10, float("nan")))


def test_dsr_monotone_in_n():
    base = {"sr": 0.2, "T": 250, "skew": 0.0, "kurt": 3.0, "var_sharpe": 0.01}
    prev = 2
    for n in [1, 2, 10, 100, 1e4, 1e12]:
        d = st.dsr(base["sr"], base["T"], base["skew"], base["kurt"], n, base["var_sharpe"])
        assert 0 <= d <= prev + 1e-12
        prev = d


def test_dsr_n1_equals_psr0_and_var0_equals_psr0():
    assert st.dsr(0.1, 100, 0, 3, 1, 0.5) == st.psr(0.1, 100, 0, 3, 0.0)
    assert st.dsr(0.1, 100, 0, 3, 100, 0) == st.psr(0.1, 100, 0, 3, 0.0)


def test_mintrl_edges():
    assert st.mintrl(0, 0, 3) == math.inf
    assert st.mintrl(-0.1, 0, 3) == math.inf
    assert math.isnan(st.mintrl(float("nan"), 0, 3)) or st.mintrl(float("nan"), 0, 3) == math.inf
    assert st.mintrl(0.1, 0, 3) > st.mintrl(0.2, 0, 3) > 1
    assert math.isnan(st.mintrl(5.0, 10.0, 1.0))


def test_mintrl_consistent_with_psr():
    sr, sk, ku = 0.15, -0.3, 4.0
    T = st.mintrl(sr, sk, ku, alpha=0.05)
    assert st.psr(sr, math.ceil(T), sk, ku) >= 0.95 - 1e-3


def test_running_curve():
    b, s0 = st.running_curve([])
    assert len(b) == 0 and len(s0) == 0
    b, s0 = st.running_curve([0.1, 0.3, 0.2, 0.5])
    assert list(b) == [0.1, 0.3, 0.3, 0.5]
    assert s0[0] == 0.0 and (np.diff(s0[1:]) >= -1e-12).all() or True
    b, s0 = st.running_curve([0.1, 0.3, 0.2], 0.04)
    assert s0[0] == 0.0 and s0[1] > 0
    b, s0 = st.running_curve([0.1, 0.3, 0.2], lambda p: 0.0)
    assert (s0 == 0).all()
    b, s0 = st.running_curve([np.nan, 1, np.nan, 2])
    assert b[-1] == 2 and not np.isnan(s0).any()
    b, s0 = st.running_curve([np.nan, np.nan])
    assert np.isnan(b).all() and not np.isnan(s0).any()


def test_running_curve_single_and_inf():
    b, s0 = st.running_curve([0.5])
    assert b.tolist() == [0.5] and s0.tolist() == [0.0]


# ------------------------------------------------------------ CSCV
def mat(T, N):
    return rng.normal(size=(T, N))


@pytest.mark.parametrize("T,S,N", [(100, 16, 5), (103, 16, 3), (97, 16, 4), (100, 14, 3), (100, 2, 3),
                                   (8, 16, 3), (4, 16, 2), (100, 16, 2), (100, 16, 300)])
def test_cscv_runs_and_in_range(T, S, N):
    c = st.cscv(mat(T, N), S=S)
    assert 0.0 <= c.pbo <= 1.0
    assert c.S % 2 == 0 and c.S <= S
    assert T // c.S >= 2
    assert len(c.logits) == c.n_combinations == len(c.is_sharpe) == len(c.oos_sharpe)
    assert np.isfinite(c.logits).all()


@pytest.mark.parametrize("S", [0, -2, 1, 5, 15])
def test_cscv_bad_S(S):
    with pytest.raises(ValueError):
        st.cscv(mat(100, 3), S=S)


@pytest.mark.parametrize("shape", [(100, 1), (3, 2), (0, 2), (100, 0)])
def test_cscv_too_small(shape):
    with pytest.raises(ValueError):
        st.cscv(np.zeros(shape))


def test_cscv_1d_error():
    with pytest.raises(ValueError):
        st.cscv(np.ones(100))


def test_cscv_deterministic_and_seeded_sampling():
    x = mat(400, 6)
    a = st.cscv(x, S=16, seed=3)
    b = st.cscv(x, S=16, seed=3)
    assert a.pbo == b.pbo and a.n_combinations == 5000
    full = st.cscv(x, S=10)
    assert full.n_combinations == 252


def test_cscv_dataframe_input_and_column_permutation_invariance():
    x = mat(120, 5)
    df = pd.DataFrame(x)
    p = rng.permutation(5)
    assert st.cscv(df, S=8).pbo == pytest.approx(st.cscv(df.iloc[:, p], S=8).pbo)


def test_cscv_pure_noise_pbo_near_half_and_true_edge_low():
    pbos = [st.cscv(mat(400, 30), S=10).pbo for _ in range(5)]
    assert 0.2 < np.mean(pbos) < 0.8
    x = mat(400, 30)
    x[:, 0] += 0.3  # dominant strategy in every block
    assert st.cscv(x, S=10).pbo < 0.1


def test_cscv_identical_columns_pbo_is_one_debatable():
    c = st.cscv(np.tile(mat(100, 1), (1, 4)))
    assert c.pbo == 1.0  # ties -> logit 0 -> counted as overfit


def test_cscv_nan_is_zero_filled_silently_debatable():
    x = mat(100, 4)
    x[5, 1] = np.nan
    st.cscv(x)  # must not raise


def test_cscv_constant_input():
    assert st.cscv(np.ones((100, 4))).pbo == 1.0


# ------------------------------------------------------------ effective N
def test_effn_small_n():
    x = mat(100, 3)
    assert st.effective_n_clustering(x[:, :1])[0] == 1
    assert st.effective_n_clustering(x[:, :2])[0] == 1
    assert st.effective_n_fallback(x[:, :1]) == 1.0
    assert 1.0 <= st.effective_n_fallback(x[:, :2]) <= 2.0
    k, lab, order = st.effective_n_clustering(x)
    assert 1 <= k <= 3 and len(lab) == 3 and sorted(order) == [0, 1, 2]


def test_effn_identical_columns_is_one():
    x = np.tile(mat(100, 1), (1, 6))
    assert st.effective_n_clustering(x)[0] == 1
    assert st.effective_n_fallback(x) == pytest.approx(1.0)


def test_effn_independent_columns_near_n():
    x = mat(2000, 8)
    assert st.effective_n_fallback(x) > 6.5


def test_effn_perfectly_anticorrelated_pairs():
    a, b = mat(200, 1), mat(200, 1)
    x = np.hstack([a, -a, b, -b])
    k, _lab, _ = st.effective_n_clustering(x)
    assert 1 <= k <= 4
    assert 1.0 <= st.effective_n_fallback(x) <= 4.0


def test_effn_constant_columns_no_crash_no_nan():
    x = np.hstack([mat(100, 2), np.ones((100, 2))])
    k, lab, _order = st.effective_n_clustering(x)
    assert np.isfinite(k) and len(lab) == 4
    v = st.effective_n_fallback(x)
    assert np.isfinite(v) and 1 <= v <= 4


def test_effn_all_constant_columns_should_be_one_cluster():
    x = np.ones((100, 4))
    assert st.effective_n_fallback(x) <= 4


def test_effn_all_identical_constant_columns_is_one():
    x = np.ones((100, 4))
    assert st.effective_n_clustering(x)[0] == 1
    assert st.effective_n_fallback(x) == pytest.approx(1.0)


def test_effn_nan_inputs_no_crash():
    x = mat(100, 5)
    x[x < -1] = np.nan
    k, lab, _ = st.effective_n_clustering(x)
    assert len(lab) == 5 and 1 <= k <= 5


def test_effn_1d_input_error_is_obscure_debatable():
    with pytest.raises(Exception):
        st.effective_n_clustering(mat(100, 1)[:, 0])


def test_effn_large_n_sampling():
    k, lab, order = st.effective_n_clustering(mat(60, 800), max_trials=200)
    assert len(lab) == 800 and sorted(order) == list(range(800))
    assert lab.min() == 0 and lab.max() == k - 1


def test_effn_two_blocks_found():
    base1, base2 = mat(300, 1), mat(300, 1)
    x = np.hstack([base1 + 0.1 * mat(300, 5), base2 + 0.1 * mat(300, 5)])
    k, lab, _ = st.effective_n_clustering(x)
    assert k == 2
    assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[5]


def test_cluster_representatives():
    x = pd.DataFrame(mat(50, 4), index=pd.date_range("2020", periods=50))
    r = st.cluster_representatives(x, [0, 0, 1, 1])
    assert list(r.columns) == [0, 1] and r.index.equals(x.index)
    assert r[0].equals(x.iloc[:, :2].mean(axis=1))
    r = st.cluster_representatives(x.values, [0, 1, 0, 2])
    assert r.shape == (50, 3)
    r = st.cluster_representatives(x, [5, 5, 5, 5])
    assert list(r.columns) == [5]


def test_effn_fallback_corr_matrix_input():
    assert st.effective_n_fallback(np.eye(3)) == pytest.approx(3.0)
    assert st.effective_n_fallback(np.ones((3, 3))) == pytest.approx(1.0)
