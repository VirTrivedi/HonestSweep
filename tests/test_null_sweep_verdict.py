"""Verdict behaviour of Study.honest() on pure-noise sweeps.

Background: the null calibration study (PR #58, benchmarks/research/results/null_calibration_reps300.md)
shows that on random-walk data the positive verdict and the raw-N DSR > 0.95 are essentially
never produced. PBO is deliberately NOT asserted here: on null data it is about a coin flip
(0.18-0.69 across seeds; the PR #58 table has PBO > 0.5 in roughly 43-57% of null sweeps).

Grid choice matters: the lookback x hold grid of tests/strategies.momentum smooths the P&L with
.rolling(hold).mean(). That divides the per-period std by ~sqrt(hold) and so inflates the Sharpe,
while PSR/DSR assume iid returns (the Sharpe's sampling sd is ~sqrt(hold/T), not 1/sqrt(T)). On
null data that grid gave raw-N DSR >= 0.95 on 23.5% and a positive verdict on 20.0% of sweeps
(PR #60, benchmarks/research/results/correlated_grid_fp_reps200.md). This is a limitation of the iid-returns
assumption, not an implementation bug. It is not the shape of the flagship demo, where `hold` is a
rebalance interval (0/200 false positives, PR #60). Position-smoothed holds and a lookback x lag
grid also give 0%. This test therefore uses the lookback x lag grid, which matches the PR #58
calibration (no positive verdicts).
"""
import itertools

import numpy as np
import pandas as pd

import honestsweep as hs

SEEDS = range(6)
GRID = {"lookback": [2, 3, 5, 8, 10, 15, 20, 30, 40, 60], "lag": [1, 2, 3, 4, 5, 6]}
N_GRID = 60
POSITIVE = "survives deflation"   # substring of the positive verdict in results.Results.honest
NEGATIVE = "likely overfit"


def lag_momentum(data, lookback, lag):
    """Sign of the trailing `lookback` return, traded `lag` bars later (momentum-style sweep)."""
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(lag)
    return (sig * r).iloc[lookback + lag:].dropna()


def _random_walk(seed, n=500):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, n)}, index=idx)


def _signal_data(seed, n=500, phi=0.3):
    """Returns with a genuine, exploitable AR(1) momentum component."""
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.01, n)
    r = np.empty(n)
    r[0] = e[0]
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return pd.DataFrame({"ret": r}, index=pd.bdate_range("2018-01-01", periods=n))


def _sweep(tmp_path, data, tag):
    s = hs.Study(tag, data=data, root=tmp_path / tag)
    s.strategy(lag_momentum)
    return s.run(GRID, n_jobs=1, progress=False).honest()


def test_null_sweeps_never_survive_deflation(tmp_path):
    assert len(list(itertools.product(*GRID.values()))) == N_GRID
    for seed in SEEDS:
        h = _sweep(tmp_path, _random_walk(seed), f"null{seed}")
        assert h.n_trials_raw == N_GRID
        assert POSITIVE not in h.verdict, (seed, h.verdict)
        assert NEGATIVE in h.verdict, (seed, h.verdict)
        assert h.dsr_raw_n < 0.95, (seed, h.dsr_raw_n)
        assert any("deflated Sharpe probability" in f for f in h.flags), (seed, h.flags)


def test_injected_signal_can_reach_deflated_significance(tmp_path):
    """Sanity companion: with a genuine AR(1) momentum component the sweep sometimes does clear
    raw-N DSR >= 0.95 (seeded: 3 of 6 seeds do; the exact count is not asserted)."""
    hs_ = [_sweep(tmp_path, _signal_data(seed), f"sig{seed}") for seed in SEEDS]
    assert max(h.dsr_raw_n for h in hs_) >= 0.95
    assert any(POSITIVE in h.verdict for h in hs_)
    assert all(h.n_trials_raw == N_GRID for h in hs_)
