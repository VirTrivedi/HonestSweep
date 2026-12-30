"""Reference tests: every expected number below is hard-coded from an external source.

Sources
-------
[DSR14]  Bailey & Lopez de Prado (2014), "The Deflated Sharpe Ratio", J. Portfolio Mgmt 40(5).
         Author copy: https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
[PSR12]  Bailey & Lopez de Prado (2012), "The Sharpe Ratio Efficient Frontier", J. Risk 15(2).
         Author copy: https://www.davidhbailey.com/dhbpapers/sharpe-frontier.pdf
[PBO17]  Bailey, Borwein, Lopez de Prado & Zhu (2017), "The Probability of Backtest
         Overfitting", J. Computational Finance 20(4).
         Author copy: https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf
[skfolio] skfolio 1.18.8 (skfolio.measures.probabilistic_sharpe_ratio, deflated_sharpe_ratio,
         expected_max_sharpe_ratio). Values were produced once and pasted here; skfolio is not
         a runtime or test dependency. skfolio uses ddof=1 Sharpe, biased skew, NON-excess
         kurtosis, T-1 in the PSR numerator, per-period (not annualized) quantities, i.e. the
         same conventions as honestsweep.stats.
skfolio has no MinTRL; MinTRL is checked against the published tables of [PSR12].
"""
import math

import numpy as np
import pytest

from honestsweep.stats import cscv, dsr, effective_n_fallback, expected_max_sharpe, mintrl, psr

# --- [DSR14] "A numerical example" (p. 9-10) ---------------------------------------------
# Annualized SR 2.5, 250 obs/year, T=1250, skew -3, kurtosis 10, N=100, V[SR_n]=1/2 (annualized
# units, so 1/(2*250) per period). Paper: SR0 ~ 0.1132, DSR ~ 0.9004; N=46 -> 0.9505;
# Normal returns -> 0.9505 after N=88.
SR_D = 2.5 / math.sqrt(250)
V_D = 0.5 / 250


def test_dsr14_expected_max_sharpe_and_dsr():
    assert expected_max_sharpe(100, V_D) == pytest.approx(0.1132, abs=5e-5)
    assert dsr(SR_D, 1250, -3, 10, 100, V_D) == pytest.approx(0.9004, abs=5e-5)


def test_dsr14_threshold_trial_counts():
    assert dsr(SR_D, 1250, -3, 10, 46, V_D) == pytest.approx(0.9505, abs=5e-5)
    assert dsr(SR_D, 1250, -3, 10, 47, V_D) < 0.95 < dsr(SR_D, 1250, -3, 10, 46, V_D)
    assert dsr(SR_D, 1250, 0, 3, 88, V_D) == pytest.approx(0.9505, abs=5e-5)
    assert dsr(SR_D, 1250, 0, 3, 89, V_D) < 0.95 < dsr(SR_D, 1250, 0, 3, 88, V_D)


# --- [PSR12] section 3 hedge fund example (p. 10): monthly SR 0.458, T=24 ------------------
def test_psr12_hedge_fund_example():
    assert psr(0.458, 24, 0.0, 3.0) == pytest.approx(0.982, abs=5e-4)
    assert psr(0.458, 24, -2.448, 10.164) == pytest.approx(0.913, abs=5e-4)
    assert psr(0.458, 36, -2.448, 10.164) == pytest.approx(0.953, abs=1e-3)  # "3 years instead of 2"


# --- [PSR12] section 5, Figures 8-11: MinTRL in years at 95% -------------------------------
@pytest.mark.parametrize(
    "per_year, skew, kurt, years",
    [
        (250, 0.0, 3.0, 2.73),   # Fig 8, daily IID Normal, SR 2 vs benchmark 1 (annualized)
        (52, 0.0, 3.0, 2.83),    # Fig 9, weekly
        (12, 0.0, 3.0, 3.24),    # Fig 10, monthly
        (12, -0.72, 5.78, 4.99), # Fig 11, monthly, HFR aggregate (Brooks & Kat 2002)
    ],
)
def test_psr12_mintrl_tables(per_year, skew, kurt, years):
    n = mintrl(2 / math.sqrt(per_year), skew, kurt, 1 / math.sqrt(per_year))
    assert n / per_year == pytest.approx(years, abs=5e-3)


# --- [skfolio 1.18.8] same inputs, same conventions ----------------------------------------
# r = default_rng(42).standard_t(5, 300) * 0.01 + 0.0006
# sr=0.03751481309015051 skew=-0.22487169711221586 kurt(non-excess)=4.707878639729041 T=300
SK_SR, SK_SKEW, SK_KURT, SK_T = 0.03751481309015051, -0.22487169711221586, 4.707878639729041, 300


@pytest.mark.parametrize(
    "bench, expected",
    [(0.0, 0.7407163129288148), (0.03, 0.5514457943093775), (0.08, 0.23236344086488026)],
)
def test_psr_matches_skfolio(bench, expected):
    # skfolio.measures.probabilistic_sharpe_ratio(r, benchmark_sharpe_ratio=bench)
    assert psr(SK_SR, SK_T, SK_SKEW, SK_KURT, bench) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "n, v, expected",
    [
        (2, 1e-4, 0.005197553442805939),
        (10, 4e-4, 0.031491966026915),
        (100, 4e-4, 0.05061205786403364),
        (1000, 1e-3, 0.10293598043757492),
        (7.5, 2e-4, 0.02014414782276878),  # fractional (effective) N
    ],
)
def test_expected_max_sharpe_matches_skfolio(n, v, expected):
    # skfolio.measures.expected_max_sharpe_ratio(n, sqrt(v))
    assert expected_max_sharpe(n, v) == pytest.approx(expected, rel=1e-12)


def test_dsr_matches_skfolio():
    # skfolio.measures.deflated_sharpe_ratio(r, trials), trials = 50 draws, V = var(ddof=1)
    v = 0.0011349269063335348
    assert expected_max_sharpe(50, v) == pytest.approx(0.07668563792246973, rel=1e-12)
    assert dsr(SK_SR, SK_T, SK_SKEW, SK_KURT, 50, v) == pytest.approx(0.2501391274753909, rel=1e-12)


# --- effective N: [DSR14] Appendix A.3, Eq. (8)-(9): N_hat = rho_hat + (1 - rho_hat) * M ----
def test_effective_n_matches_dsr14_eq9():
    for m, rho in [(10, 0.5), (100, 0.65), (275, 0.65), (50, 0.1)]:
        c = np.full((m, m), rho)
        np.fill_diagonal(c, 1.0)
        assert effective_n_fallback(c) == pytest.approx(rho + (1 - rho) * m)
    # unequal correlations: rho_hat is the equal-weighted mean of the off-diagonal (Eq. 8)
    c = np.array([[1.0, 0.2, 0.4], [0.2, 1.0, 0.6], [0.4, 0.6, 1.0]])
    rho = (0.2 + 0.4 + 0.6) / 3
    assert effective_n_fallback(c) == pytest.approx(rho + (1 - rho) * 3)


# --- CSCV [PBO17] Algorithm 2.3, hand-checkable brute force --------------------------------
# T=8, N=3, S=4 (blocks of 2 rows) -> C(4,2)=6 combinations. For each: pick the IS-best trial,
# rank its OOS Sharpe ascending (1 = worst), omega = rank/(N+1), logit = ln(omega/(1-omega)).
# Expected values were computed with an independent pure-Python implementation
# (itertools + statistics) and are listed in itertools.combinations order of IS blocks.
CSCV_X = np.array([
    [0.02, 0.01, -0.01], [0.00, 0.03, 0.02],
    [0.01, -0.02, 0.03], [0.03, 0.00, -0.02],
    [-0.01, 0.02, 0.01], [0.02, 0.01, 0.00],
    [0.00, -0.01, 0.04], [0.01, 0.02, -0.03],
])


def test_cscv_brute_force_example():
    r = cscv(CSCV_X, S=4)
    L = math.log(3.0)  # omega = 3/4 -> ln 3 ; omega = 1/4 -> -ln 3 ; omega = 1/2 -> 0
    assert r.n_combinations == 6 and r.S == 4
    np.testing.assert_allclose(r.logits, [0.0, -L, L, L, 0.0, 0.0], atol=1e-12)
    # PBO counts lambda <= 0: four of six combinations (the three lambda == 0 and one < 0)
    assert r.pbo == pytest.approx(4 / 6)
    # first combination (blocks 0,1 in-sample): IS Sharpes [1.1619, 0.2402, 0.2100], trial 0
    # wins IS; its OOS Sharpe 0.3873 ranks 2nd of [0.3873, 0.7071, 0.1732]
    assert r.is_sharpe[0] == pytest.approx(1.1619, abs=5e-5)
    assert r.oos_sharpe[0] == pytest.approx(0.3873, abs=5e-5)
