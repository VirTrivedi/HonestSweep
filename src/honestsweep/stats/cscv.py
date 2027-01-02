"""Combinatorially symmetric cross-validation (Bailey, Borwein, Lopez de Prado, Zhu 2017)."""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from .core import is_constant


@dataclass
class CSCVResult:
    pbo: float
    logits: np.ndarray       # lambda per combination
    is_sharpe: np.ndarray    # IS Sharpe of the IS-best config, per combination
    oos_sharpe: np.ndarray   # OOS Sharpe of that same config
    n_combinations: int
    S: int = 0               # block count actually used


_CHUNK_ELEMENTS = 1 << 20  # combos x trials handled per chunk (8 MB per float64 array)


def _block_sum(blocks: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """``blocks[picks[i]].sum(0)`` for every row i of ``picks`` at once (c x N), adding the picked
    blocks left to right like the reduction it replaces."""
    acc = blocks[picks[:, 0]]
    for p in range(1, picks.shape[1]):
        acc += blocks[picks[:, p]]
    return acc


def _sharpe_from_sums(n, s, ss):
    mean = s / n
    var = (ss - n * mean**2) / (n - 1)
    sd = np.sqrt(np.clip(var, 0, None))
    with np.errstate(invalid="ignore", divide="ignore"):
        # constant columns (shared threshold, relative to the RMS level: scale-free)
        rms = np.sqrt(ss / n)
        sr = np.where(is_constant(sd, rms), 0.0, mean / sd)
    return sr


def cscv(returns_df, S: int = 16, max_combinations: int = 5000, seed: int = 0) -> CSCVResult:
    """CSCV on a T x N matrix (rows time, cols trials).

    S must be even; it is lowered automatically (by 2) until each block has >= 2 rows.
    Leftover rows (T mod S) are dropped from the end. When C(S, S/2) > max_combinations,
    max_combinations distinct combinations are sampled (seeded). Ties in OOS rank use
    average rank. omega = rank/(N+1), lambda = ln(omega/(1-omega)), PBO = share(lambda <= 0).

    Invalid parameters (S not a positive even int, max_combinations < 1, input not 2-D or too
    small) raise ValueError. NaN entries are zero-filled; if any entry is +-inf the result has
    pbo = NaN, empty arrays and n_combinations = 0.
    """
    if isinstance(S, bool) or not isinstance(S, (int, np.integer)) or S % 2 or S < 2:
        raise ValueError(f"S must be a positive even integer, got {S!r}")
    if isinstance(max_combinations, bool) or not isinstance(max_combinations, (int, np.integer)) \
            or max_combinations < 1:
        raise ValueError(f"max_combinations must be a positive integer, got {max_combinations!r}")
    S = int(S)
    X = np.asarray(returns_df, dtype=float)
    if X.ndim != 2:
        raise ValueError("returns_df must be 2-D (T x N)")
    T, N = X.shape
    while S > 2 and T // S < 2:
        S -= 2
    if T // S < 2 or N < 2:
        raise ValueError("need at least 4 rows and 2 trials for CSCV")
    L = T // S
    if np.isinf(X[: L * S]).any():
        e = np.empty(0)
        return CSCVResult(pbo=float("nan"), logits=e, is_sharpe=e.copy(), oos_sharpe=e.copy(),
                          n_combinations=0, S=S)
    X = np.nan_to_num(X[: L * S])
    blocks = X.reshape(S, L, N)
    bs, bss = blocks.sum(axis=1), (blocks**2).sum(axis=1)  # S x N

    half = S // 2
    total = math.comb(S, half)
    if total <= max_combinations:
        combos = list(itertools.combinations(range(S), half))
    else:
        rng = np.random.default_rng(seed)
        seen: set[tuple[int, ...]] = set()
        while len(seen) < max_combinations:
            seen.add(tuple(sorted(rng.choice(S, size=half, replace=False).tolist())))
        combos = sorted(seen)

    n = half * L
    ins_all = np.asarray(combos, dtype=np.intp).reshape(len(combos), half)
    in_mask = np.zeros((len(combos), S), dtype=bool)
    np.put_along_axis(in_mask, ins_all, True, axis=1)
    oos_all = np.nonzero(~in_mask)[1].reshape(len(combos), S - half)  # ascending, like setdiff1d
    logit_list: list[float] = []
    is_parts: list[np.ndarray] = []
    oos_parts: list[np.ndarray] = []
    # combinations are processed in chunks; the block sums are added one block at a time in
    # ascending block order, exactly as ``bs[ins].sum(0)`` does, so the numbers are bit-identical
    step = max(1, min(512, _CHUNK_ELEMENTS // N))
    for lo in range(0, len(combos), step):
        ins, oos = ins_all[lo:lo + step], oos_all[lo:lo + step]
        sr_is = _sharpe_from_sums(n, _block_sum(bs, ins), _block_sum(bss, ins))
        sr_oos = _sharpe_from_sums(n, _block_sum(bs, oos), _block_sum(bss, oos))
        b = sr_is.argmax(axis=1)
        rows = np.arange(len(ins))
        is_parts.append(sr_is[rows, b])
        v = sr_oos[rows, b]
        # average rank, as scipy.stats.rankdata: (# below) + (# equal, itself included + 1) / 2
        rank = (sr_oos < v[:, None]).sum(axis=1) + ((sr_oos == v[:, None]).sum(axis=1) + 1) / 2
        rank = np.where(np.isnan(sr_oos).any(axis=1), np.nan, rank)  # rankdata propagates NaN
        oos_parts.append(v)
        for r in (rank / (N + 1)).tolist():  # math.log, not np.log: bit-identical to the scalar loop
            logit_list.append(math.log(r / (1 - r)))
    is_sr = np.concatenate(is_parts)
    oos_sr = np.concatenate(oos_parts)
    logits = np.array(logit_list)
    return CSCVResult(
        pbo=float(np.mean(logits <= 0)),
        logits=logits,
        is_sharpe=is_sr,
        oos_sharpe=oos_sr,
        n_combinations=len(combos),
        S=S,
    )
