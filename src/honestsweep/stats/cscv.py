"""Combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado, Zhu 2017)."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata


@dataclass
class CSCVResult:
    pbo: float
    logits: np.ndarray       # lambda per combination
    is_sharpe: np.ndarray    # IS Sharpe of the IS-best config, per combination
    oos_sharpe: np.ndarray   # OOS Sharpe of that same config
    n_combinations: int
    S: int = 0               # block count actually used


def _sharpe_from_sums(n, s, ss):
    mean = s / n
    var = (ss - n * mean**2) / (n - 1)
    sd = np.sqrt(np.clip(var, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        # volatility floor relative to the RMS level: scale-free, and flags constant
        # columns (var from sums carries ~1e-8 relative round-off noise)
        rms = np.sqrt(ss / n)
        sr = np.where(sd > 1e-7 * rms, mean / sd, 0.0)
    return sr


def cscv(returns_df, S: int = 16, max_combinations: int = 5000, seed: int = 0) -> CSCVResult:
    """CSCV on a T x N matrix (rows time, cols trials).

    S must be even; it is lowered automatically (by 2) until each block has >= 2 rows.
    Leftover rows (T mod S) are dropped from the end. When C(S, S/2) > max_combinations,
    max_combinations distinct combinations are sampled (seeded). Ties in OOS rank use
    average rank. omega = rank/(N+1), lambda = ln(omega/(1-omega)), PBO = share(lambda <= 0).
    """
    if S % 2 or S < 2:
        raise ValueError("S must be a positive even integer")
    X = np.asarray(returns_df, dtype=float)
    if X.ndim != 2:
        raise ValueError("returns_df must be 2-D (T x N)")
    T, N = X.shape
    while S > 2 and T // S < 2:
        S -= 2
    if T // S < 2 or N < 2:
        raise ValueError("need at least 4 rows and 2 trials for CSCV")
    L = T // S
    X = np.nan_to_num(X[: L * S])
    blocks = X.reshape(S, L, N)
    bs, bss = blocks.sum(axis=1), (blocks**2).sum(axis=1)  # S x N

    half = S // 2
    total = math.comb(S, half)
    if total <= max_combinations:
        combos = list(itertools.combinations(range(S), half))
    else:
        rng = np.random.default_rng(seed)
        seen = set()
        while len(seen) < max_combinations:
            seen.add(tuple(sorted(rng.choice(S, size=half, replace=False).tolist())))
        combos = sorted(seen)

    all_idx = np.arange(S)
    logits, is_sr, oos_sr = [], [], []
    n = half * L
    for c in combos:
        ins = np.array(c)
        oos = np.setdiff1d(all_idx, ins)
        sr_is = _sharpe_from_sums(n, bs[ins].sum(0), bss[ins].sum(0))
        sr_oos = _sharpe_from_sums(n, bs[oos].sum(0), bss[oos].sum(0))
        b = int(np.argmax(sr_is))
        rank = rankdata(sr_oos)[b]  # 1..N
        omega = rank / (N + 1)
        logits.append(math.log(omega / (1 - omega)))
        is_sr.append(sr_is[b])
        oos_sr.append(sr_oos[b])
    logits = np.array(logits)
    return CSCVResult(
        pbo=float(np.mean(logits <= 0)),
        logits=logits,
        is_sharpe=np.array(is_sr),
        oos_sharpe=np.array(oos_sr),
        n_combinations=len(combos),
        S=S,
    )
