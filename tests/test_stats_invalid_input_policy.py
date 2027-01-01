"""Invalid PARAMETERS raise ValueError; bad DATA gives NaN (docs/statistics.md, "Invalid input policy")."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from honestsweep import Study
from honestsweep import stats as st
from honestsweep.results import Results, check_periods_per_year, periods_per_year_from_meta
from honestsweep.stats import core
from honestsweep.stats.cscv import _sharpe_from_sums
from tests.helpers import store

RNG = np.random.default_rng(0)
R = RNG.normal(0.001, 0.01, 200)
R_INF = R.copy()
R_INF[5] = np.inf
MAT = RNG.normal(0, 0.01, (120, 6))


@pytest.fixture(autouse=True)
def _no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", message=".*physical cores.*")
        yield


# -- bad data -> NaN ---------------------------------------------------------------------
@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_sharpe_moments_inf_is_nan(bad):
    r = R.copy(); r[3] = bad
    assert np.isnan(st.sharpe(r))
    sk, ku = st.moments(r)
    assert np.isnan(sk) and np.isnan(ku)


def test_nan_is_missing_not_corrupt():
    r = R.copy(); r[3] = np.nan
    assert st.sharpe(r) == pytest.approx(st.sharpe(np.delete(R, 3)))
    assert np.isfinite(st.sharpe(r)) and all(np.isfinite(st.moments(r)))


def test_constant_is_defined():
    assert st.sharpe(np.full(50, 0.1)) == 0.0
    assert st.moments(np.full(50, 0.1)) == (0.0, 3.0)


def test_psr_mintrl_nonfinite_inputs_are_nan():
    for bad in (np.nan, np.inf):
        assert np.isnan(st.psr(bad, 100, 0.0, 3.0))
        assert np.isnan(st.psr(0.1, 100, bad, 3.0))
        assert np.isnan(st.psr(0.1, 100, 0.0, bad))
        assert np.isnan(st.mintrl(bad, 0.0, 3.0))
        assert np.isnan(st.mintrl(0.1, 0.0, bad))


def test_expected_max_sharpe_nan_variance_is_nan():
    assert np.isnan(st.expected_max_sharpe(10, np.nan))
    assert np.isnan(st.dsr(0.1, 100, 0.0, 3.0, 10, np.inf))


def test_cscv_inf_is_nan_pbo():
    m = MAT.copy(); m[10, 2] = np.inf
    res = st.cscv(m)
    assert np.isnan(res.pbo) and res.n_combinations == 0 and res.logits.size == 0


def test_effective_n_fallback_bad_data_is_nan():
    m = MAT.copy(); m[0, 0] = -np.inf
    assert np.isnan(st.effective_n_fallback(m))
    assert np.isnan(st.effective_n_fallback(np.empty((0, 3))))
    assert np.isnan(st.effective_n_fallback(MAT[:1]))


def test_effective_n_clustering_inf_is_missing():
    m = MAT.copy(); m[0, 0] = np.inf
    k, labels, _ = st.effective_n_clustering(m)
    assert 1 <= k <= 6 and len(labels) == 6


def test_running_curve_failed_trials_are_ignored():
    best, sr0 = st.running_curve([np.nan, 0.1, np.inf, 0.2])
    assert np.isnan(best[0]) and best[1:].tolist() == [0.1, 0.1, 0.2]
    assert len(sr0) == 4 and np.isfinite(sr0).all()


# -- invalid parameters -> ValueError ----------------------------------------------------
@pytest.mark.parametrize("fn", [st.sharpe, st.moments])
def test_series_functions_reject_2d(fn):
    with pytest.raises(ValueError, match="1-D"):
        fn(np.ones((5, 2)))


@pytest.mark.parametrize("n", [0, 0.5, -3, np.nan, np.inf, None, True])
def test_n_trials_invalid(n):
    with pytest.raises(ValueError, match="n_trials"):
        st.expected_max_sharpe(n, 0.01)
    with pytest.raises(ValueError, match="n_trials"):
        st.dsr(0.1, 100, 0.0, 3.0, n, 0.01)


def test_n_trials_one_and_zero_variance_are_zero():
    assert st.expected_max_sharpe(1, 0.01) == 0.0
    assert st.expected_max_sharpe(10, 0.0) == 0.0


def test_negative_variance_rejected():
    with pytest.raises(ValueError, match="var_sharpe"):
        st.expected_max_sharpe(10, -0.1)


@pytest.mark.parametrize("alpha", [0, 1, 2, -0.1, np.nan])
def test_mintrl_alpha(alpha):
    with pytest.raises(ValueError, match="alpha"):
        st.mintrl(0.1, 0.0, 3.0, alpha=alpha)
    assert st.mintrl(0.1, 0.0, 3.0, alpha=0.5) == pytest.approx(1.0)


def test_running_curve_rejects_2d():
    with pytest.raises(ValueError, match="1-D"):
        st.running_curve(np.ones((3, 2)))


@pytest.mark.parametrize("kw", [{"S": 4.0}, {"S": 3}, {"S": 0}, {"S": True},
                                {"max_combinations": 0}, {"max_combinations": -1},
                                {"max_combinations": 2.5}])
def test_cscv_bad_params(kw):
    with pytest.raises(ValueError):
        st.cscv(MAT, **kw)


def test_cscv_bad_shape():
    with pytest.raises(ValueError, match="2-D"):
        st.cscv(MAT[:, 0])


def test_effective_n_bad_params():
    with pytest.raises(ValueError, match="2-D"):
        st.effective_n_fallback(MAT[:, 0])
    with pytest.raises(ValueError, match="2-D"):
        st.effective_n_clustering(MAT[:, 0])
    with pytest.raises(ValueError, match="max_trials"):
        st.effective_n_clustering(MAT, max_trials=0)
    with pytest.raises(ValueError, match="labels"):
        st.cluster_representatives(pd.DataFrame(MAT), np.zeros(5, dtype=int))


# -- one shared constant-series rule ------------------------------------------------------
def test_cscv_uses_shared_constant_helper():
    assert not hasattr(core, "_CONST_REL_TOL")
    # a column whose relative std sits between the old 1e-12 and 1e-7 floors: constant for both
    x = 0.1 * (1 + 3e-9 * RNG.standard_normal(60))
    assert st.sharpe(x) == 0.0
    assert st.moments(x) == (0.0, 3.0)
    n = 30
    a, b = x[:n], x[n:]
    sr = _sharpe_from_sums(n, np.array([a.sum()]), np.array([(a * a).sum()]))
    assert sr[0] == 0.0
    # just above the threshold both agree it is NOT constant
    y = 0.1 * (1 + 1e-5 * RNG.standard_normal(60))
    assert st.sharpe(y) != 0.0
    sr = _sharpe_from_sums(n, np.array([y[:n].sum()]), np.array([(y[:n] ** 2).sum()]))
    assert sr[0] != 0.0
    _ = b


@pytest.mark.parametrize("rel", [1e-10, 1e-9, 1e-8, 1e-6, 1e-5])
def test_sharpe_and_cscv_agree_on_constant(rel):
    x = 0.1 * (1 + rel * RNG.standard_normal(40))
    n = 20
    a = x[:n]
    sr_cscv = _sharpe_from_sums(n, np.array([a.sum()]), np.array([(a * a).sum()]))[0]
    sd = a.std(ddof=1)
    assert (sr_cscv == 0.0) == bool(core.is_constant(sd, np.sqrt(np.mean(a * a))))


# -- periods_per_year ----------------------------------------------------------------------
@pytest.mark.parametrize("bad", [0, -5, np.nan, np.inf, -np.inf, "252", True, None, [252]])
def test_check_ppy_rejects(bad):
    with pytest.raises(ValueError, match="periods_per_year"):
        check_periods_per_year(bad)


def test_check_ppy_accepts():
    assert check_periods_per_year(252) == 252
    assert check_periods_per_year(np.int64(12)) == 12
    assert check_periods_per_year(52.0) == 52 and isinstance(check_periods_per_year(52.0), int)
    assert check_periods_per_year(2.5) == 2.5


def test_ppy_from_meta():
    assert periods_per_year_from_meta(None) == 252
    assert periods_per_year_from_meta("12") == 12
    for raw in ("abc", "0", "-1", "nan", "inf", ""):
        with pytest.raises(ValueError, match="ledger"):
            periods_per_year_from_meta(raw)


def _study(tmp_path, request):
    idx = pd.bdate_range("2020-01-01", periods=120)
    d = pd.DataFrame({"r": RNG.normal(0.001, 0.01, 120)}, index=idx)
    s = Study("s", data=d, root=tmp_path / "s")
    s.strategy(lambda d, k=1: d["r"] * k)
    request.addfinalizer(s.ledger.close)
    return s


@pytest.mark.parametrize("bad", [0, -5, float("nan"), float("inf"), "252", True])
def test_study_run_rejects_bad_ppy_before_running(tmp_path, request, bad):
    s = _study(tmp_path, request)
    with pytest.raises(ValueError, match="periods_per_year must be a positive finite number"):
        s.run({"k": [1]}, periods_per_year=bad, progress=False)
    assert s.trials().empty


def test_study_run_stores_ppy(tmp_path, request):
    s = _study(tmp_path, request)
    s.run({"k": [1, 2]}, periods_per_year=12, progress=False, n_jobs=1)
    assert store.meta(s, "periods_per_year") == "12"
    assert s.results().ppy == 12


def test_results_rejects_bad_ppy(tmp_path, request):
    s = _study(tmp_path, request)
    with pytest.raises(ValueError, match="periods_per_year"):
        Results(s, 0)


def test_honest_runs_clean_on_policy_paths(tmp_path, request):
    s = _study(tmp_path, request)
    s.run({"k": [1, 2, 3, 4]}, progress=False, n_jobs=1)
    h = s.honest()
    assert np.isfinite(h.dsr_raw_n)


def test_honest_nan_dsr_is_undefined_not_survives(tmp_path, request, monkeypatch):
    import honestsweep.stats as stats_mod

    s = _study(tmp_path, request)
    s.run({"k": [1, 2, 3, 4]}, progress=False, n_jobs=1)
    monkeypatch.setattr(stats_mod, "dsr", lambda *a, **k: float("nan"))
    h = s.honest()
    assert "survives deflation" not in h.verdict
    assert "undefined" in h.verdict
    assert any("undefined" in f for f in h.flags)
