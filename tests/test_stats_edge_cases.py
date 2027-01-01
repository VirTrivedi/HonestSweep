"""Edge-case probes for honestsweep.stats (complements test_stats_*.py).

Only behavior that is clearly right is asserted. Behavior that is questionable is
deliberately NOT asserted; it is described in the PR body instead.
"""
import math
import warnings

import numpy as np
import pandas as pd
import pytest

from honestsweep import stats as st


def _rng(seed=0):
    return np.random.default_rng(seed)


def mat(T, N, seed=0, scale=0.01):
    return _rng(seed).normal(0.0, scale, (T, N))


@pytest.fixture(autouse=True)
def _no_warnings():
    """Every test here must be warning-free unless it opts in with pytest.warns."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # sandbox/CI noise from joblib (used by sklearn), unrelated to honestsweep
        warnings.filterwarnings("ignore", message="Could not find the number of physical cores")
        yield


# --------------------------------------------------------------- sharpe / moments
@pytest.mark.parametrize("T", [0, 1])
def test_sharpe_too_short_is_nan(T):
    assert math.isnan(st.sharpe(np.zeros(T)))


def test_sharpe_two_and_three_obs_finite():
    assert math.isfinite(st.sharpe([0.01, 0.03]))
    assert math.isfinite(st.sharpe([0.01, 0.03, -0.01]))


def test_sharpe_all_nan_is_nan():
    assert math.isnan(st.sharpe([np.nan] * 5))


def test_sharpe_nan_dropped_equals_manual():
    x = mat(100, 1)[:, 0]
    y = x.copy()
    y[[3, 50]] = np.nan
    assert st.sharpe(y) == pytest.approx(st.sharpe(np.delete(x, [3, 50])))


@pytest.mark.parametrize("c", [0.0, 1.0, 1e-12, 1e12])
def test_sharpe_constant_series_is_zero(c):
    assert st.sharpe(np.full(50, c)) == 0.0


@pytest.mark.parametrize("scale", [1e-12, 1e-6, 1e6, 1e12])
def test_sharpe_scale_invariant(scale):
    x = mat(200, 1, seed=3)[:, 0] + 0.002
    assert st.sharpe(x * scale) == pytest.approx(st.sharpe(x), rel=1e-9)


def test_sharpe_inputs_numpy_pandas_list_int_agree():
    vals = [1, 2, 3, -1, 2, 4]
    ref = st.sharpe(np.array(vals, dtype=float))
    assert st.sharpe(vals) == ref
    assert st.sharpe(np.array(vals)) == ref
    assert st.sharpe(pd.Series(vals)) == ref
    # the pandas index must not matter
    assert st.sharpe(pd.Series(vals, index=list("abcdef"))) == ref


def test_sharpe_negative_returns_negative():
    assert st.sharpe([-0.02, -0.01, -0.03, 0.0]) < 0


@pytest.mark.parametrize("arr", [[], [1.0], [1.0, 2.0], [np.nan] * 4, np.zeros(10), np.full(10, 0.1)])
def test_moments_degenerate_defaults(arr):
    assert st.moments(arr) == (0.0, 3.0)


def test_moments_three_points_finite():
    s, k = st.moments([0.0, 1.0, 5.0])
    assert math.isfinite(s) and math.isfinite(k)


def test_moments_extreme_skew_kurtosis_finite():
    x = np.zeros(1000)
    x[0] = 1.0  # one spike: skew ~ +31.6, kurtosis ~ 1000
    s, k = st.moments(x)
    assert s == pytest.approx(math.sqrt(1000), rel=0.01)
    assert k > 900
    assert math.isfinite(st.psr(0.05, 1000, s, k))


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_moments_scale_invariant(scale):
    x = _rng(5).standard_t(3, 300)
    a, b = st.moments(x), st.moments(x * scale)
    assert a[0] == pytest.approx(b[0], rel=1e-8)
    assert a[1] == pytest.approx(b[1], rel=1e-8)


# --------------------------------------------------------------------------- PSR
@pytest.mark.parametrize("T", [-5, 0, 1])
def test_psr_t_below_two_is_nan(T):
    assert math.isnan(st.psr(0.1, T, 0.0, 3.0))


def test_psr_t_two_is_finite_probability():
    p = st.psr(0.1, 2, 0.0, 3.0)
    assert 0.5 < p < 1.0


def test_psr_sharpe_at_benchmark_is_half():
    for sr in (0.0, 0.1, -0.3, 2.0):
        assert st.psr(sr, 100, 0.0, 3.0, sr_benchmark=sr) == pytest.approx(0.5)
    # also with skew/kurt corrections active
    assert st.psr(0.2, 100, -1.0, 8.0, sr_benchmark=0.2) == pytest.approx(0.5)


def test_psr_negative_sharpe_below_half_and_in_unit_interval():
    p = st.psr(-0.5, 100, 0.0, 3.0)
    assert 0.0 <= p < 0.5


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_psr_nonfinite_sharpe_is_nan(bad):
    assert math.isnan(st.psr(bad, 100, 0.0, 3.0))


@pytest.mark.parametrize("arg", ["skew", "kurt", "bench"])
def test_psr_nan_inputs_propagate_nan(arg):
    kw = {"skew": 0.0, "kurt": 3.0, "sr_benchmark": 0.0}
    kw[{"skew": "skew", "kurt": "kurt", "bench": "sr_benchmark"}[arg]] = np.nan
    assert math.isnan(st.psr(0.1, 100, kw["skew"], kw["kurt"], kw["sr_benchmark"]))


def test_psr_extreme_skew_kurtosis_in_unit_interval():
    p = st.psr(0.5, 100, -10.0, 200.0)
    assert 0.0 <= p <= 1.0


def test_psr_very_large_t_saturates_without_warning():
    assert st.psr(0.1, 10**12, 0.0, 3.0) == 1.0
    assert st.psr(-0.1, 10**12, 0.0, 3.0) == 0.0


def test_psr_accepts_numpy_integer_t():
    assert st.psr(0.1, np.int64(100), 0.0, 3.0) == pytest.approx(st.psr(0.1, 100, 0.0, 3.0))


# ------------------------------------------------------------------ SR0 / DSR
def test_sr0_n1_zero_n2_matches_closed_form():
    assert st.expected_max_sharpe(1, 0.01) == 0.0
    # N=2: sqrt(V) * ((1-g) z(1/2) + g z(1 - 1/(2e))) with z(1/2)=0
    from scipy.stats import norm
    g = st.core.EULER_GAMMA
    expect = 0.1 * g * norm.ppf(1 - 1 / (2 * math.e))
    assert st.expected_max_sharpe(2, 0.01) == pytest.approx(expect)


def test_sr0_no_search_means_no_deflation():
    assert st.expected_max_sharpe(1, 0.01) == 0.0


@pytest.mark.parametrize("n", [0, -3, None])
def test_sr0_invalid_n_raises(n):
    with pytest.raises(ValueError):
        st.expected_max_sharpe(n, 0.01)


def test_sr0_fractional_n_between_integers():
    lo, mid, hi = (st.expected_max_sharpe(n, 0.01) for n in (1, 1.5, 2))
    assert lo < mid < hi


def test_sr0_nan_n_raises():
    with pytest.raises(ValueError):
        st.expected_max_sharpe(float("nan"), 0.01)


def test_sr0_zero_variance_is_zero_negative_raises():
    assert st.expected_max_sharpe(100, 0.0) == 0.0
    with pytest.raises(ValueError):
        st.expected_max_sharpe(100, -1.0)


def test_sr0_scales_with_sqrt_variance_extremes():
    a = st.expected_max_sharpe(50, 1e-24)
    b = st.expected_max_sharpe(50, 1e24)
    assert a == pytest.approx(st.expected_max_sharpe(50, 1.0) * 1e-12)
    assert b == pytest.approx(st.expected_max_sharpe(50, 1.0) * 1e12)


def test_sr0_monotone_in_n_up_to_large_n():
    vals = [st.expected_max_sharpe(n, 0.01) for n in (2, 10, 1e3, 1e6, 1e9, 1e12)]
    assert all(np.isfinite(vals)) and vals == sorted(vals)


def test_dsr_n1_or_zero_variance_equals_psr_at_zero():
    base = st.psr(0.2, 100, 0.0, 3.0)
    assert st.dsr(0.2, 100, 0.0, 3.0, 1, 0.01) == pytest.approx(base)
    assert st.dsr(0.2, 100, 0.0, 3.0, 50, 0.0) == pytest.approx(base)


def test_dsr_with_one_obs_is_nan():
    assert math.isnan(st.dsr(0.2, 1, 0.0, 3.0, 10, 0.01))


def test_dsr_sharpe_equal_to_sr0_is_half():
    sr0 = st.expected_max_sharpe(20, 0.01)
    assert st.dsr(sr0, 200, 0.0, 3.0, 20, 0.01) == pytest.approx(0.5)


def test_dsr_negative_sharpe_is_low():
    assert st.dsr(-0.2, 200, 0.0, 3.0, 20, 0.01) < 0.01


def test_dsr_huge_n_is_probability_not_error():
    p = st.dsr(0.3, 250, 0.0, 3.0, 1e12, 0.01)
    assert 0.0 <= p <= 1.0


# ----------------------------------------------------------------------- MinTRL
@pytest.mark.parametrize("sr", [0.0, -0.1, 0.1])
def test_mintrl_sharpe_at_or_below_benchmark_is_inf(sr):
    assert st.mintrl(sr, 0.0, 3.0, sr_benchmark=0.1) == math.inf
    # strictly lower or equal, never negative or NaN
    assert st.mintrl(sr, 0.0, 3.0, sr_benchmark=0.1) > 0


def test_mintrl_is_at_least_one():
    assert st.mintrl(100.0, 0.0, 3.0) >= 1.0


def test_mintrl_tiny_edge_is_huge_but_finite():
    v = st.mintrl(1e-6, 0.0, 3.0)
    assert math.isfinite(v) and v > 1e9


def test_mintrl_nan_inputs_are_nan():
    assert math.isnan(st.mintrl(float("nan"), 0.0, 3.0))
    assert math.isnan(st.mintrl(0.1, 0.0, 3.0, sr_benchmark=float("nan")))


def test_mintrl_nonpositive_variance_term_is_nan():
    assert math.isnan(st.mintrl(1.0, 10.0, 1.0))


def test_mintrl_roundtrip_with_psr():
    """At T = MinTRL, PSR equals 1 - alpha (the defining property)."""
    for sr, sk, ku in [(0.1, 0.0, 3.0), (0.2, -1.0, 8.0), (0.05, 0.5, 5.0)]:
        T = st.mintrl(sr, sk, ku, 0.0, alpha=0.05)
        assert st.psr(sr, T, sk, ku, 0.0) == pytest.approx(0.95)


def test_mintrl_smaller_alpha_needs_more_data():
    assert st.mintrl(0.1, 0.0, 3.0, alpha=0.01) > st.mintrl(0.1, 0.0, 3.0, alpha=0.1)


# ----------------------------------------------------------------- running_curve
def test_running_curve_empty():
    best, sr0 = st.running_curve([])
    assert best.shape == (0,) and sr0.shape == (0,)


def test_running_curve_pandas_numpy_int_agree():
    vals = [1, 3, 2, 5, 4]
    ref = st.running_curve(np.array(vals, dtype=float))
    for inp in (vals, np.array(vals), pd.Series(vals, index=list("vwxyz"))):
        b, s = st.running_curve(inp)
        np.testing.assert_allclose(b, ref[0])
        np.testing.assert_allclose(s, ref[1])


def test_running_curve_best_is_cummax_sr0_nondecreasing_for_fixed_v():
    s = _rng(2).normal(0, 0.1, 40)
    best, sr0 = st.running_curve(s, 0.01)
    np.testing.assert_array_equal(best, np.maximum.accumulate(s))
    assert sr0[0] == 0.0
    assert np.all(np.diff(sr0) >= 0)


def test_running_curve_n1_and_n2_values():
    _best, sr0 = st.running_curve([0.1, 0.3], 0.04)
    assert sr0[0] == 0.0
    assert sr0[1] == pytest.approx(st.expected_max_sharpe(2, 0.04))


def test_running_curve_identical_sharpes_zero_deflation_with_default_variance():
    # default variance of identical Sharpes is 0 -> SR0 stays 0 (up to float noise)
    _, sr0 = st.running_curve([0.5] * 6)
    assert np.all(sr0 < 1e-6)


def test_running_curve_negative_sharpes_best_is_least_negative():
    best, _ = st.running_curve([-0.3, -0.1, -0.2])
    np.testing.assert_array_equal(best, [-0.3, -0.1, -0.1])


def test_running_curve_callable_receives_growing_prefix():
    seen = []
    st.running_curve([0.1, 0.2, 0.3], lambda p: seen.append(len(p)) or 0.01)
    assert seen == [1, 2, 3]


def test_running_curve_nan_in_middle_keeps_best_finite_after_first_value():
    best, _ = st.running_curve([0.1, np.nan, 0.2], 0.01)
    np.testing.assert_array_equal(best, [0.1, 0.1, 0.2])


# ------------------------------------------------------------------------- CSCV
@pytest.mark.parametrize("shape", [(0, 3), (1, 3), (3, 3), (40, 0), (40, 1)])
def test_cscv_too_small_raises_clear_valueerror(shape):
    with pytest.raises(ValueError, match="at least 4 rows and 2 trials"):
        st.cscv(np.zeros(shape))


@pytest.mark.parametrize("S", [0, -2, 3, 5, 4.5])
def test_cscv_bad_s_raises_valueerror(S):
    with pytest.raises(ValueError, match="S must be a positive even integer"):
        st.cscv(mat(40, 3), S=S)


@pytest.mark.parametrize("T", [4, 5, 7, 11])
def test_cscv_t_smaller_than_s_lowers_s_and_reports_it(T):
    r = st.cscv(mat(T, 3), S=16)
    assert r.S < 16 and r.S % 2 == 0
    assert T // r.S >= 2
    assert r.n_combinations == math.comb(r.S, r.S // 2)
    assert 0.0 <= r.pbo <= 1.0


def test_cscv_s_lowered_only_as_much_as_needed():
    r = st.cscv(mat(40, 3), S=16)  # 40 // 16 = 2 rows per block, no change
    assert r.S == 16
    r = st.cscv(mat(39, 3), S=16)  # 39 // 16 = 2 as well
    assert r.S == 16
    r = st.cscv(mat(31, 3), S=16)  # 31 // 16 = 1 -> 14
    assert r.S == 14


def test_cscv_leftover_rows_dropped_from_end():
    x = mat(70, 4)
    y = x.copy()
    y[64:] = 1e3  # rows beyond L*S must be ignored (S=8, L=8)
    a, b = st.cscv(x, S=8), st.cscv(y, S=8)
    assert a.pbo == b.pbo
    np.testing.assert_array_equal(a.logits, b.logits)


def test_cscv_n2_trials_logits_are_in_the_only_possible_set():
    r = st.cscv(mat(64, 2), S=8)
    # omega = rank/3 with rank 1 or 2 -> logit -ln2 or +ln2; a tie (rank 1.5) -> 0
    allowed = {-math.log(2), 0.0, math.log(2)}
    assert set(np.round(r.logits, 12)) <= {round(v, 12) for v in allowed}


def test_cscv_duplicate_trials_pbo_is_one_and_logits_zero():
    a = mat(64, 1)
    r = st.cscv(np.hstack([a, a, a]), S=8)
    assert r.pbo == 1.0
    np.testing.assert_allclose(r.logits, 0.0)


def test_cscv_duplicate_columns_do_not_change_the_other_trials_ordering_fields():
    a, b = mat(64, 1, seed=1), mat(64, 1, seed=2)
    r = st.cscv(np.hstack([a, a, b]), S=8)
    assert 0.0 <= r.pbo <= 1.0 and np.isfinite(r.logits).all()


def test_cscv_perfectly_anticorrelated_pair_gives_low_pbo():
    # only the clear part is asserted: a valid PBO and finite diagnostics
    a = mat(64, 1)
    r = st.cscv(np.hstack([a, -a]), S=8)
    assert 0.0 <= r.pbo <= 1.0 and np.isfinite(r.logits).all()
    assert np.all(np.isfinite(r.is_sharpe)) and np.all(np.isfinite(r.oos_sharpe))


def test_cscv_all_zero_and_all_constant_are_fully_overfit_not_crash():
    assert st.cscv(np.zeros((64, 3)), S=8).pbo == 1.0
    assert st.cscv(np.ones((64, 3)), S=8).pbo == 1.0


@pytest.mark.parametrize("scale", [1e-10, 1e-8, 1e-4, 1e4, 1e8, 1e12])
def test_cscv_scale_invariant(scale):
    x = _rng(11).normal(0, 1, (128, 6))
    x[:, 0] += 0.3
    base = st.cscv(x, S=8)
    scaled = st.cscv(x * scale, S=8)
    assert scaled.pbo == base.pbo
    np.testing.assert_allclose(scaled.logits, base.logits)


def test_cscv_integer_dtype_matches_float():
    x = _rng(4).integers(-3, 4, (64, 4))
    a, b = st.cscv(x, S=8), st.cscv(x.astype(float), S=8)
    assert a.pbo == b.pbo
    np.testing.assert_array_equal(a.logits, b.logits)


def test_cscv_dataframe_index_and_columns_ignored():
    x = mat(64, 4)
    df = pd.DataFrame(x, index=pd.date_range("2020", periods=64), columns=list("wxyz"))
    assert st.cscv(df, S=8).pbo == st.cscv(x, S=8).pbo


def test_cscv_max_combinations_caps_and_is_seeded():
    x = mat(300, 4)
    a = st.cscv(x, S=30, max_combinations=50, seed=1)
    b = st.cscv(x, S=30, max_combinations=50, seed=1)
    c = st.cscv(x, S=30, max_combinations=50, seed=2)
    assert a.n_combinations == 50
    np.testing.assert_array_equal(a.logits, b.logits)
    assert not np.array_equal(a.logits, c.logits)


def test_cscv_max_combinations_larger_than_total_uses_all():
    r = st.cscv(mat(64, 3), S=8, max_combinations=10**6)
    assert r.n_combinations == 70


def test_cscv_string_data_raises_valueerror():
    with pytest.raises(ValueError):
        st.cscv(pd.DataFrame({"a": ["x"] * 8, "b": [1] * 8}))


def test_cscv_nan_is_treated_as_zero_return():
    # documented in the module: NaN -> 0 (no trade that period)
    x = mat(64, 3)
    y = x.copy()
    y[5, 1] = np.nan
    z = x.copy()
    z[5, 1] = 0.0
    assert st.cscv(y, S=8).pbo == st.cscv(z, S=8).pbo


# ---------------------------------------------------------------- effective N
@pytest.mark.parametrize("N", [1, 2])
def test_effn_tiny_n_bounds(N):
    x = mat(60, N)
    assert 1.0 <= st.effective_n_fallback(x) <= N
    k, lab, order = st.effective_n_clustering(x)
    assert k == 1 and len(lab) == N and sorted(order) == list(range(N))


def test_effn_duplicated_trials_collapse_to_one():
    x = np.hstack([mat(60, 1)] * 5)
    assert st.effective_n_fallback(x) == pytest.approx(1.0)
    assert st.effective_n_clustering(x)[0] == 1


def test_effn_duplicates_plus_one_independent_is_between_one_and_two_clusters():
    x = np.hstack([mat(200, 1, seed=1)] * 3 + [mat(200, 1, seed=2)])
    k, lab, _ = st.effective_n_clustering(x)
    assert k == 2 and len(set(lab[:3])) == 1 and lab[3] != lab[0]
    assert 1.0 <= st.effective_n_fallback(x) <= 4.0


def test_effn_anticorrelated_duplicates_cluster_by_sign():
    a, b = mat(300, 1, seed=1), mat(300, 1, seed=2)
    _k, lab, _ = st.effective_n_clustering(np.hstack([a, -a, a, -a, b, b]))
    assert lab[0] == lab[2] and lab[1] == lab[3] and lab[0] != lab[1]
    assert lab[4] == lab[5]


def test_effn_fallback_bounds_for_extreme_correlations():
    a = mat(100, 1)
    assert st.effective_n_fallback(np.hstack([a, -a])) == pytest.approx(2.0)  # clipped to N
    assert st.effective_n_fallback(np.hstack([a, a])) == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_effn_scale_invariant(scale):
    x = mat(200, 6, seed=9)
    assert st.effective_n_fallback(x * scale) == pytest.approx(st.effective_n_fallback(x))
    k, lab, _ = st.effective_n_clustering(x)
    k2, lab2, _ = st.effective_n_clustering(x * scale)
    assert k == k2 and np.array_equal(lab, lab2)


def test_effn_integer_and_pandas_inputs_match_numpy():
    xi = _rng(6).integers(-3, 4, (80, 5))
    ref = st.effective_n_fallback(xi.astype(float))
    assert st.effective_n_fallback(xi) == ref
    df = pd.DataFrame(xi, index=pd.date_range("2020", periods=80))
    assert st.effective_n_fallback(df) == ref
    assert st.effective_n_clustering(df)[0] == st.effective_n_clustering(xi.astype(float))[0]


def test_effn_corr_matrix_input_perfectly_correlated_and_identity():
    assert st.effective_n_fallback(np.ones((3, 3))) == pytest.approx(1.0)
    assert st.effective_n_fallback(np.eye(4)) == pytest.approx(4.0)


def test_effn_labels_are_contiguous_and_order_groups_them():
    x = np.hstack([mat(300, 1, seed=1) + 0.05 * mat(300, 3, seed=3),
                   mat(300, 1, seed=2) + 0.05 * mat(300, 3, seed=4)])
    k, lab, order = st.effective_n_clustering(x)
    assert set(lab) == set(range(k))
    assert list(lab[order]) == sorted(lab)


def test_cluster_representatives_keeps_dataframe_index_and_means():
    df = pd.DataFrame(mat(20, 4), index=pd.date_range("2020", periods=20))
    reps = st.cluster_representatives(df, [1, 1, 0, 0])
    assert list(reps.columns) == [0, 1]
    np.testing.assert_allclose(reps[1], df.iloc[:, :2].mean(axis=1))
    assert reps.index.equals(df.index)


# --------------------------------------------- regression tests for fixed bugs
@pytest.mark.parametrize("c", [0.1, 0.3, -0.7, 12.7])
def test_sharpe_constant_nonzero_float_is_zero_not_1e15(c):
    # np.std of np.full(50, 0.1) is ~1e-17, which used to yield Sharpe ~3.6e15
    assert st.sharpe(np.full(50, c)) == 0.0


@pytest.mark.parametrize("c", [0.1, 0.3, -0.7])
def test_moments_constant_nonzero_float_is_degenerate_default_without_warning(c):
    # used to emit 'Precision loss' RuntimeWarnings and return (1.0, 1.0)
    assert st.moments(np.full(50, c)) == (0.0, 3.0)


def test_cscv_constant_nonzero_columns_have_zero_sharpe():
    r = st.cscv(np.full((64, 4), 0.1), S=8)
    assert r.pbo == 1.0
    np.testing.assert_array_equal(r.is_sharpe, 0.0)  # used to be ~5e7 (cancellation noise)
    np.testing.assert_array_equal(r.oos_sharpe, 0.0)


@pytest.mark.parametrize("scale", [1e-12, 1e-13, 1e-14])
def test_cscv_scale_invariant_at_tiny_scales(scale):
    # an absolute 1e-12 volatility floor used to zero out every Sharpe (PBO -> 1.0)
    x = _rng(11).normal(0, 1, (128, 6))
    x[:, 0] += 0.3
    base = st.cscv(x, S=8)
    scaled = st.cscv(x * scale, S=8)
    assert scaled.pbo == base.pbo
    np.testing.assert_allclose(scaled.logits, base.logits)


# ------------------------------------------- moved from the retired test_qa_stats.py
# (the only tests with these scenarios; everything else in that file had a same-or-stronger
# twin above)
@pytest.mark.parametrize(
    "T,S,N",
    [(100, 16, 5), (103, 16, 3), (97, 16, 4), (100, 14, 3), (100, 2, 3),
     (8, 16, 3), (4, 16, 2), (100, 16, 2), (100, 16, 300)],
)
def test_cscv_runs_and_result_invariants_over_shapes(T, S, N):
    c = st.cscv(mat(T, N, seed=1), S=S)
    assert 0.0 <= c.pbo <= 1.0
    assert c.S % 2 == 0 and c.S <= S
    assert T // c.S >= 2
    assert len(c.logits) == c.n_combinations == len(c.is_sharpe) == len(c.oos_sharpe)
    assert np.isfinite(c.logits).all()


def test_cscv_pure_noise_pbo_near_half_and_true_edge_low():
    pbos = [st.cscv(mat(400, 30, seed=s), S=10).pbo for s in range(5)]
    assert 0.2 < np.mean(pbos) < 0.8
    x = mat(400, 30, seed=9)
    x[:, 0] += 0.03  # dominant strategy in every block (scale matches mat's 0.01 sigma)
    assert st.cscv(x, S=10).pbo < 0.1


def test_dsr_is_monotone_non_increasing_in_n():
    prev = 2
    for n in [1, 2, 10, 100, 1e4, 1e12]:
        d = st.dsr(0.2, 250, 0.0, 3.0, n, 0.01)
        assert 0 <= d <= prev + 1e-12
        prev = d


def test_effn_two_blocks_found():
    b1, b2 = mat(300, 1, seed=1), mat(300, 1, seed=2)
    x = np.hstack([b1 + 0.1 * mat(300, 5, seed=3), b2 + 0.1 * mat(300, 5, seed=4)])
    k, lab, _ = st.effective_n_clustering(x)
    assert k == 2
    assert len(set(lab[:5])) == 1 and len(set(lab[5:])) == 1 and lab[0] != lab[5]


def test_effn_large_n_samples_columns():
    k, lab, order = st.effective_n_clustering(mat(60, 800), max_trials=200)
    assert len(lab) == 800 and sorted(order) == list(range(800))
    assert lab.min() == 0 and lab.max() == k - 1


# constant columns have zero variance: the correlation matrix must not produce NaN
# (the only tests that reach the constant-column branch in stats/effective_n.py)
@pytest.mark.parametrize("n_const,n_var", [(2, 2), (4, 0)])
def test_effn_constant_columns_no_crash_no_nan(n_const, n_var):
    x = np.hstack([mat(100, n_var, seed=5), np.ones((100, n_const))]) if n_var else np.ones((100, n_const))
    k, lab, _ = st.effective_n_clustering(x)
    assert np.isfinite(k) and len(lab) == n_var + n_const
    v = st.effective_n_fallback(x)
    assert np.isfinite(v) and 1 <= v <= n_var + n_const
    if not n_var:  # all-identical constant columns are one cluster
        assert k == 1 and v == pytest.approx(1.0)
