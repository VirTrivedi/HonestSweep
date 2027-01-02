"""``moments`` is a NumPy implementation of scipy's biased skew / non-excess kurtosis: it must agree with
scipy (the 0.3.0 implementation) to round-off and keep the same NaN / constant / short-series semantics."""
import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from scipy import stats as sst

from honestsweep.stats import moments

RTOL = 1e-12


def _scipy(r):
    """The 0.3.0 implementation of ``moments``: the same guards, then scipy."""
    from honestsweep.stats.core import _is_constant, _series
    r = _series(r)
    if r is None:
        return float("nan"), float("nan")
    if r.size < 3 or _is_constant(r, r.std()):
        return 0.0, 3.0
    with np.errstate(all="ignore"):
        return float(sst.skew(r)), float(sst.kurtosis(r, fisher=False))


def _same(got, want):
    assert len(got) == 2
    for g, w in zip(got, want, strict=True):
        if np.isnan(w):
            assert np.isnan(g)
        else:  # skew can sit near 0 (cancellation): a small absolute slack next to the relative one
            assert g == pytest.approx(w, rel=RTOL, abs=1e-13)


@pytest.mark.parametrize("seed", range(40))
def test_random_and_heavy_tailed_match_scipy(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 3000))
    kinds = [rng.normal(size=n), rng.standard_t(2.1, size=n) * 1e-2, rng.lognormal(size=n) * 1e3,
             rng.standard_cauchy(size=n), rng.normal(size=n) * 1e-50, rng.normal(size=n) * 1e50,
             rng.normal(size=n) + 1e6, np.round(rng.normal(size=n), 1)]
    for x in kinds:
        _same(moments(x), _scipy(x))


@given(st.lists(st.floats(min_value=-1e6, max_value=1e6, allow_nan=False, allow_infinity=False),
                min_size=3, max_size=200))
@settings(max_examples=300, suppress_health_check=[HealthCheck.too_slow], deadline=None)
def test_property_matches_scipy_wherever_not_constant(xs):
    x = np.asarray(xs)
    _same(moments(x), _scipy(x))


@pytest.mark.parametrize("x", [[1.0, 2.0], [5.0], [], [1.0, 2.0, 4.0], [1.0, 2.0, 4.0, 8.0]])
def test_short_series(x):
    got = moments(np.asarray(x))
    if len(x) < 3:
        assert got == (0.0, 3.0)
    _same(got, _scipy(x))


@pytest.mark.parametrize("x", [np.full(50, 0.1), np.zeros(10), np.full(7, -3.0), 0.1 + np.zeros(1000)])
def test_constant_series_is_the_documented_pair(x):
    assert moments(x) == (0.0, 3.0)


@pytest.mark.parametrize("bad", [np.inf, -np.inf])
def test_inf_gives_nan_pair(bad):
    x = np.array([0.1, -0.2, 0.3, bad, 0.05])
    sk, ku = moments(x)
    assert np.isnan(sk) and np.isnan(ku)


def test_nan_values_are_dropped_like_missing_observations():
    rng = np.random.default_rng(3)
    x = rng.normal(size=100)
    y = np.insert(x, [5, 50], np.nan)
    assert moments(y) == moments(x)
    assert moments(np.array([np.nan, np.nan, np.nan])) == (0.0, 3.0)  # nothing left: short


def test_overflow_and_underflow_stay_nan_not_an_exception():
    for scale in (1e200, 1e-200):
        x = np.array([1.0, -2.0, 3.5, -0.5, 1.25, 2.0]) * scale
        with np.errstate(all="ignore"):
            got = moments(x)  # must not raise (ZeroDivisionError / OverflowError)
            want = _scipy(x)
        _same(got, want)


def test_not_1d_still_raises_the_same_error():
    with pytest.raises(ValueError, match="returns must be 1-D, got shape"):
        moments(np.zeros((3, 3)))


def test_returns_python_floats():
    sk, ku = moments(np.random.default_rng(0).normal(size=50))
    assert type(sk) is float and type(ku) is float
