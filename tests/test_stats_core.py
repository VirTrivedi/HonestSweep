import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy.special import ndtr, ndtri

from honestsweep.stats import dsr, expected_max_sharpe, mintrl, moments, psr, running_curve, sharpe

G = 0.5772156649015329


def test_sharpe_and_moments():
    r = np.array([0.01, -0.02, 0.03, 0.0, 0.015])
    assert math.isclose(sharpe(r), r.mean() / r.std(ddof=1))
    sk, ku = moments(np.random.default_rng(0).normal(size=200000))
    assert abs(sk) < 0.05 and abs(ku - 3.0) < 0.1  # non-excess


def test_psr_closed_form():
    sr, T, g3, g4, b = 0.1, 250, -0.5, 5.0, 0.02
    expected = ndtr((sr - b) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    assert math.isclose(psr(sr, T, g3, g4, b), expected, rel_tol=1e-12)
    # Gaussian, SR*=0: reduces to Phi(SR sqrt(T-1)/sqrt(1+SR^2/2))
    assert math.isclose(psr(0.1, 101, 0, 3), ndtr(0.1 * 10 / math.sqrt(1.005)), rel_tol=1e-12)


def test_sr0_and_dsr_closed_form():
    N, V = 100, 0.0004
    sr0 = math.sqrt(V) * ((1 - G) * ndtri(1 - 1 / N) + G * ndtri(1 - 1 / (N * math.e)))
    assert math.isclose(expected_max_sharpe(N, V), sr0, rel_tol=1e-12)
    assert 0.02 < sr0 < 0.06
    assert expected_max_sharpe(1, V) == 0.0
    sr, T, g3, g4 = 0.12, 500, 0.1, 4.0
    d = ndtr((sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2))
    assert math.isclose(dsr(sr, T, g3, g4, N, V), d, rel_tol=1e-12)


def test_mintrl_closed_form():
    sr, g3, g4 = 0.1, -0.3, 4.0
    z = ndtri(0.95)
    expected = 1 + (1 - g3 * sr + (g4 - 1) / 4 * sr**2) * (z / sr) ** 2
    assert math.isclose(mintrl(sr, g3, g4), expected, rel_tol=1e-12)
    assert mintrl(0.0, 0, 3) == float("inf")
    assert mintrl(0.05, 0, 3, sr_benchmark=0.05) == float("inf")
    # consistency: at T = MinTRL, PSR(SR*) == 1 - alpha (PSR uses T-1)
    T = mintrl(sr, g3, g4, 0.02)
    assert math.isclose(psr(sr, T, g3, g4, 0.02), 0.95, rel_tol=1e-9)


# NOTE: checks here are direct formula evaluation; published worked examples and skfolio
# cross-checks live in tests/test_stats_reference.py.

@settings(max_examples=100, deadline=None)
@given(st.floats(-0.3, 0.3), st.floats(0.001, 0.2), st.floats(-0.5, 0.5),
       st.floats(2.5, 8), st.integers(30, 2000))
def test_psr_monotone(sr, delta, g3, g4, T):
    # SR also enters the variance term for non-Gaussian moments, so only benchmark
    # monotonicity is exact here; SR monotonicity is tested for Gaussian moments below.
    assert psr(sr, T, g3, g4, 0.0) >= psr(sr, T, g3, g4, delta) - 1e-12


@settings(max_examples=100, deadline=None)
@given(st.floats(-0.3, 0.3), st.floats(0.001, 0.2), st.integers(30, 2000))
def test_psr_increases_with_sr_gaussian(sr, delta, T):
    assert psr(sr + delta, T, 0.0, 3.0) >= psr(sr, T, 0.0, 3.0)  # >= : saturates at 1.0


@settings(max_examples=100, deadline=None)
@given(st.integers(2, 5000), st.integers(1, 5000), st.floats(1e-6, 0.01))
def test_dsr_decreases_with_n(n1, extra, v):
    n2 = n1 + extra
    a = dsr(0.15, 500, 0, 3, n1, v)
    b = dsr(0.15, 500, 0, 3, n2, v)
    assert b <= a + 1e-12


def test_running_curve():
    s = np.array([0.1, 0.3, 0.2, 0.5, 0.4])
    best, sr0 = running_curve(s)
    assert list(best) == [0.1, 0.3, 0.3, 0.5, 0.5]
    assert sr0[0] == 0.0
    assert math.isclose(sr0[3], expected_max_sharpe(4, np.var(s[:4], ddof=1)))
    _, fixed = running_curve(s, 0.01)
    assert math.isclose(fixed[2], expected_max_sharpe(3, 0.01))
    _, fn = running_curve(s, lambda p: 0.02)
    assert math.isclose(fn[4], expected_max_sharpe(5, 0.02))


def test_prime_cpu_count_never_raises():
    from honestsweep.stats.effective_n import _prime_cpu_count

    _prime_cpu_count()
    _prime_cpu_count()


def test_clustering_quiet_without_sysctl(tmp_path):
    """With no sysctl/lscpu on PATH, clustering must not emit loky warnings/tracebacks."""
    import os
    import subprocess
    import sys

    code = (
        "import numpy as np, pandas as pd\n"
        "from honestsweep.stats.effective_n import effective_n_clustering\n"
        "r = np.random.default_rng(0).normal(size=(300, 12))\n"
        "print(effective_n_clustering(pd.DataFrame(r))[0])\n"
    )
    if sys.platform == "win32":
        # sysctl is irrelevant on Windows, and an emptied env breaks winsock init
        # (WinError 10106); keep the environment intact there.
        env = dict(os.environ)
    else:
        env = {"PATH": str(tmp_path), "HOME": str(tmp_path)}
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    assert 1 <= int(p.stdout.strip()) <= 12  # cluster count varies with sklearn/numpy; test is about noise
    for bad in ("sysctl", "Traceback", "UserWarning", "Errno"):
        assert bad not in p.stderr, p.stderr


def _running_curve_reference(sharpes_in_order, var_sharpe_fn_or_value=None):
    """The pre-0.4.0 O(N^2) implementation, kept as the oracle for the vectorized one."""
    s = np.asarray(sharpes_in_order, dtype=float)
    s = np.where(np.isfinite(s), s, np.nan)
    n = s.size
    best = np.fmax.accumulate(s) if n else s.copy()
    sr0 = np.zeros(n)
    for i in range(n):
        N = i + 1
        prefix = s[:N]
        if var_sharpe_fn_or_value is None:
            fin = prefix[~np.isnan(prefix)]
            v = float(np.var(fin, ddof=1)) if fin.size >= 2 else 0.0
        elif callable(var_sharpe_fn_or_value):
            v = float(var_sharpe_fn_or_value(prefix))
        else:
            v = float(var_sharpe_fn_or_value)
        sr0[i] = expected_max_sharpe(N, v)
    return best, sr0


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("mode", ["none", "float", "callable"])
def test_running_curve_matches_reference(seed, mode):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(0, 300))
    s = rng.normal(rng.normal(0, 3), rng.uniform(0.01, 2), n)
    if n and seed % 2:
        s[rng.integers(0, n, size=max(1, n // 5))] = rng.choice([np.nan, np.inf, -np.inf])
    arg = {"none": None, "float": 0.37, "callable": lambda p: float(np.nanvar(p)) if p.size else 0.0}[mode]
    b0, r0 = _running_curve_reference(s, arg)
    b1, r1 = running_curve(s, arg)
    np.testing.assert_array_equal(b0, b1)
    np.testing.assert_allclose(r1, r0, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    "vals",
    [[], [1.0], [np.nan], [np.nan, 1.0], [2.0, 2.0, 2.0], [np.nan, np.nan, 3.0, 3.0, 4.0],
     [1e6, 1e6 + 1e-3, 1e6 + 2e-3, 1e6], [np.inf, 1.0, -np.inf, 2.0, 5.0]],
)
def test_running_curve_edge_inputs_match_reference(vals):
    b0, r0 = _running_curve_reference(vals)
    b1, r1 = running_curve(vals)
    np.testing.assert_array_equal(b0, b1)
    np.testing.assert_allclose(r1, r0, rtol=1e-9, atol=1e-12, equal_nan=True)


def test_running_curve_callable_bad_variance_semantics():
    with pytest.raises(ValueError):
        running_curve([1.0, 2.0, 3.0], lambda p: -1.0)
    _, r = running_curve([1.0, 2.0, 3.0], lambda p: float("inf"))
    assert np.isnan(r).all()  # as the scalar function: non-finite V is NaN even at N=1
