"""Why do some momentum grids pass the deflation test on pure noise? (investigation, no library change)

Not collected by pytest. Self-contained (numpy, scipy, pandas, scikit-learn via honestsweep only).
Run from the repo root:

    python benchmarks/research/correlated_grid_fp.py --check                  # mirror vs the real Study API
    python benchmarks/research/correlated_grid_fp.py --reps 200 --workers 3   # full study (see runtime below)
    python benchmarks/research/correlated_grid_fp.py --reps 20 --workers 3    # smoke test

Background. PR #59 saw that a ``lookback x hold`` momentum grid built from ``tests/strategies.py``
gave raw-N DSR >= 0.95 on 10/40 and a positive verdict on 7/40 null seeds, against ~0-2% in the
PR #58 calibration study, and guessed that the cross-trial Sharpe variance of near-duplicate
configurations was too small. This script tests that guess and finds a different mechanism:
``tests/strategies.momentum`` ends in ``.rolling(hold).mean()`` on the P&L, which keeps the mean
and divides the standard deviation by about sqrt(hold). The per-period Sharpe is then inflated by
sqrt(hold) and its sampling sd is sqrt(hold/T), but ``psr`` assumes 1/sqrt(T) (iid returns).
It is serial correlation in each trial's returns, not correlation between trials.

Grids (all on a seeded Gaussian random walk; every trial has true Sharpe 0):

* ``hold_pnl``   tests/strategies.momentum, lookback x hold: P&L is smoothed with rolling(hold).mean()
* ``pos_smooth`` same signal, but the POSITION is smoothed (sig.rolling(hold).mean() * r). Near-duplicate
                 trials, no P&L smoothing. This is the key control.
* ``lag``        lookback x lag (PR #59's passing grid)
* ``demo``       examples/null_demo.py: 20 lookbacks x 10 holds = 200 configs; ``hold`` is a rebalance
                 interval, so the P&L is not smoothed. Run at T=1000 as in the demo.
* ``indep_iid`` / ``indep_ma``  independent Gaussian trials without / with each column MA(hold)-smoothed
                 (the converse of the control: no trial correlation, but smoothed returns)

Experiments (``--exp``): ``null`` (false-positive rates, T=750; demo T=1000), ``power`` (AR(1) phi=0.3
injected signal, T=500, as in PR #59, with a matched-size power), ``slices`` (fixed hold; sd of Sharpe
vs sqrt(hold/T)), ``mvn`` (correlated-Gaussian simulation: is the SR0 formula wrong under correlation?).

Candidate fixes are implemented HERE as copies of the library formulas; nothing in src/ is changed:

* A    PSR of the best trial with T replaced by T/VIF (VIF = Bartlett-weighted autocorrelation factor, Lo 2002)
* B    every trial's Sharpe divided by sqrt(VIF_i) before argmax, V and PSR (B_q20: 20 lags; B_q6: 6 lags;
       B_oracle: VIF = hold, known only in the fixture)
* C    stationary-style circular block bootstrap of the maximum Sharpe over mean-centred trials (rows resampled
       jointly, block length 20, B=199); positive if p < 0.05
* D1   floor V at 1/T;  D2 SR0 with rho-bar N_eff;  D3 SR0 with clustering N_eff (the library's N_eff DSR)
* E    verdict rule: baseline AND VIF(best, 20 lags) <= 2

Runtime: see the footer of the results file (the committed run used --reps 200 --workers 3).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from honestsweep import stats as st

LOOKBACKS = [2, 3, 5, 8, 10, 15, 20, 30, 40, 60]
HOLDS = [1, 2, 3, 5, 8, 10]
LAGS = [1, 2, 3, 4, 5, 6]
DEMO_GRID = {"lookback": list(range(5, 105, 5)), "hold": [1, 3, 5, 10, 20, 40, 60, 80, 100, 120]}
NULL_T = {"hold_pnl": 750, "pos_smooth": 750, "lag": 750, "demo": 1000, "indep_iid": 750, "indep_ma": 750}
POWER_T = 500
PHI = 0.3
BOOT_B = 199
BOOT_BLOCK = 20


# --------------------------------------------------------------------------------------
# strategies (copied so this file stands alone; benchmarks/ is not a package)
# --------------------------------------------------------------------------------------
def hold_pnl(data, lookback, hold):          # == tests/strategies.momentum
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    return (sig * r).iloc[lookback + 1:].rolling(hold).mean().dropna()


def pos_smooth(data, lookback, hold):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1).rolling(hold, min_periods=1).mean()
    return (sig * r).iloc[lookback + 1:].dropna()


def lag_mom(data, lookback, lag):            # == tests/test_null_sweep_verdict.lag_momentum
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(lag)
    return (sig * r).iloc[lookback + lag:].dropna()


def demo_mom(data, lookback, hold):          # == examples/null_demo.momentum
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    sig = sig.iloc[::hold].reindex(r.index).ffill()
    return (sig * r).dropna()


GRIDS = {
    "hold_pnl": (hold_pnl, [LOOKBACKS, HOLDS]),
    "pos_smooth": (pos_smooth, [LOOKBACKS, HOLDS]),
    "lag": (lag_mom, [LOOKBACKS, LAGS]),
    "demo": (demo_mom, [DEMO_GRID["lookback"], DEMO_GRID["hold"]]),
}
GRID_TITLES = {
    "hold_pnl": "lookback x hold, P&L smoothed (tests/strategies.momentum, 60 cfg)",
    "pos_smooth": "lookback x hold, position smoothed (control, 60 cfg)",
    "lag": "lookback x lag (60 cfg)",
    "demo": "examples/null_demo.py grid (200 cfg, T=1000)",
    "indep_iid": "independent iid trials (60)",
    "indep_ma": "independent trials, each MA(hold) smoothed (60)",
}


def make_data(kind, T, ss):
    rng = np.random.default_rng(ss)
    e = rng.normal(0, 0.01, T)
    r = e if kind == "null" else lfilter([1.0], [1.0, -PHI], e)   # AR(1): r_t = phi r_{t-1} + e_t
    return pd.DataFrame({"ret": r}, index=pd.bdate_range("2015-01-01", periods=T))


def make_series(grid, data, ss):
    """List of per-trial return Series and the 'hold'/'lag' value of each trial (for the oracle VIF)."""
    if grid in ("indep_iid", "indep_ma"):
        rng = np.random.default_rng(ss.spawn(1)[0])
        T = len(data)
        out, hold = [], []
        for j in range(60):
            h = HOLDS[j % len(HOLDS)] if grid == "indep_ma" else 1
            x = pd.Series(rng.normal(0, 0.01, T + 20))
            s = x.rolling(h).mean().dropna().iloc[-T:] if h > 1 else x.iloc[:T]
            out.append(s.reset_index(drop=True))
            hold.append(h)
        return out, np.array(hold, dtype=float)
    fn, axes = GRIDS[grid]
    # the library expands grids with sorted keys (hold/lag before lookback), so hold/lag is the outer loop
    cfgs = [(lb, h) for h in axes[1] for lb in axes[0]]
    ser = [fn(data, *c) for c in cfgs]
    hold = np.array([c[1] if grid in ("hold_pnl",) else 1 for c in cfgs], dtype=float)
    return ser, hold


# --------------------------------------------------------------------------------------
# statistics: baseline = Results.honest (without clustering); candidate fixes
# --------------------------------------------------------------------------------------
def vif(x, q):
    """Variance inflation of the mean of a serially correlated series: 1 + 2 sum_k (1 - k/(q+1)) rho_k."""
    x = np.asarray(x, dtype=float)
    xc = x - x.mean()
    d = float(xc @ xc)
    if d == 0:
        return 1.0
    v = 1.0
    for k in range(1, q + 1):
        v += 2.0 * (1 - k / (q + 1)) * float(xc[:-k] @ xc[k:]) / d
    return max(v, 1.0)


def block_boot_max_p(mat, B=BOOT_B, L=BOOT_BLOCK, seed=0):
    """p-value of the observed best Sharpe against a circular-block-bootstrap null of the max Sharpe.

    mat: T x N (inner-joined). Columns are mean-centred (null: every trial has zero mean), rows are
    resampled in blocks of length L (circular), jointly across columns, so both the cross-correlation
    and the serial correlation of each trial are kept."""
    T = mat.shape[0]
    sd = mat.std(axis=0, ddof=1)
    obs = float(np.max(mat.mean(axis=0) / sd))
    X = mat - mat.mean(axis=0)
    rng = np.random.default_rng(seed)
    nb = -(-T // L)
    ge = 0
    for _ in range(B):
        starts = rng.integers(0, T, nb)
        idx = ((starts[:, None] + np.arange(L)[None, :]) % T).ravel()[:T]
        Y = X[idx]
        m = float(np.max(Y.mean(axis=0) / Y.std(axis=0, ddof=1)))
        ge += m >= obs
    return (1 + ge) / (B + 1)


def stats_for_sweep(ser, hold, S=16, seed=0, clustering=True):
    """Everything one null/signal sweep contributes. Mirrors Results.honest for the baseline."""
    N = len(ser)
    sh = np.array([st.sharpe(s) for s in ser])
    ib = int(np.argmax(sh))
    sr, Tb = float(sh[ib]), len(ser[ib])
    skew, kurt = st.moments(ser[ib])
    var_all = float(np.var(sh, ddof=1))
    mat = pd.concat(ser, axis=1, join="inner").dropna()
    M = mat.to_numpy()
    pbo = float(st.cscv(mat, S=S, seed=seed).pbo)
    dsr_base = st.dsr(sr, Tb, skew, kurt, N, var_all)
    out = {
        "N": N, "T": Tb, "sr": sr, "var": var_all, "pbo": pbo, "dsr_base": dsr_base,
        "psr0": st.psr(sr, Tb, skew, kurt, 0.0), "sr0": st.expected_max_sharpe(N, var_all),
        "winner_hold": float(hold[ib]), "winner_idx": ib,
        "rho_bar": float((np.corrcoef(M, rowvar=False).sum() - M.shape[1]) / (M.shape[1] * (M.shape[1] - 1))),
        "ac1_best": float(np.corrcoef(ser[ib].to_numpy()[:-1], ser[ib].to_numpy()[1:])[0, 1]),
    }
    # --- A / E: autocorrelation-adjusted PSR of the best trial
    v20 = vif(ser[ib].to_numpy(), 20)
    out["vif_best"] = v20
    sr0 = st.expected_max_sharpe(N, var_all)
    out["dsr_A"] = st.psr(sr, (Tb - 1) / v20 + 1, skew, kurt, sr0)
    out["dsr_E"] = dsr_base if v20 <= 2.0 else 0.0
    # --- B: scale every trial's Sharpe by its own VIF before argmax / V / PSR
    for tag, vifs in (("B_q20", np.array([vif(s.to_numpy(), 20) for s in ser])),
                      ("B_q6", np.array([vif(s.to_numpy(), 6) for s in ser])),
                      ("B_oracle", hold)):
        sa = sh / np.sqrt(vifs)
        jb = int(np.argmax(sa))
        sk2, ku2 = st.moments(ser[jb])
        out["dsr_" + tag] = st.dsr(float(sa[jb]), len(ser[jb]), sk2, ku2, N, float(np.var(sa, ddof=1)))
    # --- C: block bootstrap of the max
    out["p_C"] = block_boot_max_p(M, seed=seed)
    out["dsr_C"] = 1 - out["p_C"]
    # --- D: variance floor / N_eff in SR0
    out["dsr_D1"] = st.dsr(sr, Tb, skew, kurt, N, max(var_all, 1.0 / Tb))
    n_simple = st.effective_n_fallback(mat)
    out["n_eff_simple"] = n_simple
    out["dsr_D2"] = st.dsr(sr, Tb, skew, kurt, n_simple, var_all)
    if clustering:
        k, labels, _ = st.effective_n_clustering(mat, seed=seed)
        reps = st.cluster_representatives(mat, labels)
        rs = np.array([st.sharpe(reps[c]) for c in reps.columns])
        out["n_eff_clust"] = float(k)
        out["dsr_D3"] = st.dsr(sr, Tb, skew, kurt, float(k), float(np.var(rs, ddof=1)) if len(rs) > 1 else var_all)
    return out


METHODS = [("base", "baseline (library): DSR at raw N"), ("A", "A: PSR with T/VIF(best)"),
           ("B_q20", "B: Sharpe / sqrt(VIF), 20 lags"), ("B_q6", "B: Sharpe / sqrt(VIF), 6 lags"),
           ("B_oracle", "B: Sharpe / sqrt(hold) (oracle)"), ("C", "C: block bootstrap of max Sharpe (p<0.05)"),
           ("D1", "D1: floor V at 1/T"), ("D2", "D2: rho-bar N_eff in SR0"), ("D3", "D3: clustering N_eff DSR"),
           ("E", "E: baseline AND VIF(best) <= 2")]


# --------------------------------------------------------------------------------------
# worker
# --------------------------------------------------------------------------------------
def one_sweep(args):
    grid, kind, T, i, base = args
    ss = np.random.SeedSequence([base, 1 if kind == "null" else 2, T, i])   # same data across grids
    data = make_data(kind, T, ss)
    ser, hold = make_series(grid, data, ss)
    r = stats_for_sweep(ser, hold)
    r.update(grid=grid, kind=kind, i=i)
    return r


def rate(x):
    x = np.asarray(x, dtype=float)
    p = float(np.mean(x)) if len(x) else float("nan")
    return p, float(np.sqrt(p * (1 - p) / max(len(x), 1)))


def fmt(pr):
    return f"{100 * pr[0]:.1f} ({100 * pr[1]:.1f})"


def passed(df, m):
    return (df["dsr_" + m] >= 0.95) if m != "C" else (df["p_C"] < 0.05)


# --------------------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------------------
def run_pool(tasks, workers):
    rows = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, r in enumerate(ex.map(one_sweep, tasks, chunksize=4)):
            rows.append(r)
            if (n + 1) % 100 == 0:
                print(f"  {n + 1}/{len(tasks)} sweeps, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return pd.DataFrame(rows)


def exp_null(reps, workers, base, grids):
    tasks = [(g, "null", NULL_T[g], i, base) for g in grids for i in range(reps)]
    return run_pool(tasks, workers)


def exp_power(reps, workers, base, grids):
    tasks = [(g, k, POWER_T, i, base) for g in grids for k in ("null", "signal") for i in range(reps)]
    return run_pool(tasks, workers)


def md_null(df):
    L = ["| grid | cfg | T | median V | mean rho | DSR>=.95 baseline | verdict positive (DSR & PBO<=.5) | PBO>.5 | PSR(0)>.95 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for g, d in df.groupby("grid", sort=False):
        L.append(f"| {GRID_TITLES[g]} | {int(d.N.iloc[0])} | {NULL_T[g]} | {d['var'].median():.5f} | {d.rho_bar.mean():.2f} | "
                 f"{fmt(rate(d.dsr_base >= .95))} | {fmt(rate((d.dsr_base >= .95) & (d.pbo <= .5)))} | "
                 f"{fmt(rate(d.pbo > .5))} | {fmt(rate(d.psr0 > .95))} |")
    L += ["", f"Reference: 1/T for T=750 is {1 / 750:.5f}; for T=1000 {1 / 1000:.5f} (the cross-trial Sharpe variance of independent null trials).", ""]
    return "\n".join(L)


def md_features(df):
    d = df[df.grid == "hold_pnl"]
    fp = d[d.dsr_base >= .95]
    nf = d[d.dsr_base < .95]
    L = ["| group | n | mean winner hold | share winner hold>=8 | mean lag-1 autocorr of winner | mean VIF(best) | median V | mean rho | mean N_eff (rho-bar) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, x in (("false-positive seeds (DSR>=.95)", fp), ("other seeds", nf), ("all seeds", d)):
        if len(x) == 0:
            continue
        L.append(f"| {name} | {len(x)} | {x.winner_hold.mean():.2f} | {(x.winner_hold >= 8).mean():.2f} | {x.ac1_best.mean():.2f} | "
                 f"{x.vif_best.mean():.2f} | {x['var'].median():.5f} | {x.rho_bar.mean():.2f} | {x.n_eff_simple.mean():.1f} |")
    wh = d.groupby("winner_hold").apply(lambda x: pd.Series({"seeds": len(x), "DSR>=.95": float((x.dsr_base >= .95).mean())}), include_groups=False)
    L += ["", "Winner's `hold` (hold_pnl grid, baseline):", "", "| winner hold | seeds | share with DSR>=.95 |", "|---|---|---|"]
    for h, r in wh.iterrows():
        L.append(f"| {int(h)} | {int(r.seeds)} | {100 * r['DSR>=.95']:.0f}% |")
    return "\n".join(L) + "\n"


def md_fixes(df):
    L = []
    for g, d in df.groupby("grid", sort=False):
        L += [f"**{GRID_TITLES[g]}**, {len(d)} null sweeps", "",
              "| method | pass rate % (s.e.) | verdict positive with PBO<=.5 % (s.e.) |", "|---|---|---|"]
        for m, title in METHODS:
            if "dsr_" + m not in d and m != "C":
                continue
            if m == "D3" and "dsr_D3" not in d:
                continue
            p = passed(d, m)
            L.append(f"| {title} | {fmt(rate(p))} | {fmt(rate(p & (d.pbo <= .5)))} |")
        L.append("")
    return "\n".join(L)


def md_power(df):
    L = []
    for g in df.grid.unique():
        d0 = df[(df.grid == g) & (df.kind == "null")]
        d1 = df[(df.grid == g) & (df.kind == "signal")]
        L += [f"**{GRID_TITLES[g].replace(', T=1000', '')}** at T={POWER_T}: {len(d0)} null and {len(d1)} signal (AR(1) phi={PHI}) sweeps", "",
              "| method | null pass % (s.e.) | power at nominal 0.95 % (s.e.) | matched-size power % (threshold = null 95th pct) |", "|---|---|---|---|"]
        for m, title in METHODS:
            if m == "D3" and "dsr_D3" not in d0:
                continue
            if m == "C":
                s0, s1 = 1 - d0.p_C.to_numpy(), 1 - d1.p_C.to_numpy()
            else:
                s0, s1 = d0["dsr_" + m].to_numpy(), d1["dsr_" + m].to_numpy()
            thr = np.quantile(s0, 0.95)
            matched = rate(s1 > thr) if m != "E" else (float("nan"), float("nan"))
            p0 = rate(d0.p_C < 0.05) if m == "C" else rate(s0 >= 0.95)
            p1 = rate(d1.p_C < 0.05) if m == "C" else rate(s1 >= 0.95)
            ms = "-" if m == "E" else fmt(matched)
            L.append(f"| {title} | {fmt(p0)} | {fmt(p1)} | {ms} |")
        L.append("")
    return "\n".join(L)


# ---- slices: fixed hold, sd of Sharpe vs sqrt(hold/T) ---------------------------------------
def slice_one(args):
    h, i, base = args
    ss = np.random.SeedSequence([base, 1, 750, i])
    data = make_data("null", 750, ss)
    ser = [hold_pnl(data, lb, h) for lb in LOOKBACKS]
    sh = np.array([st.sharpe(s) for s in ser])
    ib = int(np.argmax(sh))
    sk, ku = st.moments(ser[ib])
    return h, sh, st.dsr(sh[ib], len(ser[ib]), sk, ku, len(ser), float(np.var(sh, ddof=1)))


def exp_slices(reps, workers, base):
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(slice_one, [(h, i, base) for h in HOLDS for i in range(reps)], chunksize=8))
    L = ["| hold | sd of Sharpe across seeds and lookbacks | sqrt(hold/T) | 1/sqrt(T) | DSR>=.95 within the 10-config slice % (s.e.) |", "|---|---|---|---|---|"]
    for h in HOLDS:
        sh = np.concatenate([r[1] for r in res if r[0] == h])
        d = [r[2] for r in res if r[0] == h]
        L.append(f"| {h} | {sh.std(ddof=1):.4f} | {np.sqrt(h / 750):.4f} | {np.sqrt(1 / 750):.4f} | {fmt(rate(np.array(d) >= .95))} |")
    return "\n".join(L) + "\n"


# ---- mvn: is SR0 wrong for correlated Gaussian trials? --------------------------------------
def mvn_one(args):
    rho, N, T, reps, seed = args
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        f = rng.standard_normal((T, 1))
        e = rng.standard_normal((T, N))
        x = np.sqrt(rho) * f + np.sqrt(1 - rho) * e
        sh = np.array([st.sharpe(x[:, j]) for j in range(N)])
        ib = int(np.argmax(sh))
        sk, ku = st.moments(x[:, ib])
        v = float(np.var(sh, ddof=1))
        out.append((sh[ib], v, st.expected_max_sharpe(N, v), st.dsr(sh[ib], T, sk, ku, N, v)))
    return rho, np.array(out)


def exp_mvn(reps, workers, base):
    N, T = 60, 750
    rhos = [0.0, 0.3, 0.6, 0.9, 0.99]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(mvn_one, [(r, N, T, reps, int(base + 10 * k)) for k, r in enumerate(rhos)]))
    L = ["| rho (equicorrelated, iid in time) | mean max Sharpe (exact MC) | sd of max Sharpe | mean SR0 formula (V = cross-section var) | mean V (x1/T) | DSR>=.95 % (s.e.) |", "|---|---|---|---|---|---|"]
    for rho, a in res:
        L.append(f"| {rho} | {a[:, 0].mean():.4f} | {a[:, 0].std(ddof=1):.4f} | {a[:, 2].mean():.4f} | {a[:, 1].mean() * 750:.2f} | {fmt(rate(a[:, 3] >= .95))} |")
    return "\n".join(L) + "\n"


def exp_empirical_corr(reps, base):
    """Exact simulation of Gaussian iid-in-time trials with the realised correlation matrix of a real null sweep."""
    L = ["| grid (corr matrix of one seeded null sweep, N and T as in the sweep) | realised max Sharpe, mean over simulated draws | SR0 formula (mean) | DSR>=.95 % (s.e.) |", "|---|---|---|---|"]
    for g in ("hold_pnl", "pos_smooth", "lag", "demo"):
        ss = np.random.SeedSequence([base, 1, NULL_T[g], 0])
        ser, _ = make_series(g, make_data("null", NULL_T[g], ss), ss)
        mat = pd.concat(ser, axis=1, join="inner").dropna().to_numpy()
        C = np.corrcoef(mat, rowvar=False)
        Lc = np.linalg.cholesky(C + 1e-9 * np.eye(len(C)))
        T, N = len(mat), C.shape[0]
        rng = np.random.default_rng(base + 7)
        a = []
        for _ in range(reps):
            x = rng.standard_normal((T, N)) @ Lc.T
            sh = np.array([st.sharpe(x[:, j]) for j in range(N)])
            ib = int(np.argmax(sh))
            sk, ku = st.moments(x[:, ib])
            v = float(np.var(sh, ddof=1))
            a.append((sh[ib], st.expected_max_sharpe(N, v), st.dsr(sh[ib], T, sk, ku, N, v)))
        a = np.array(a)
        L.append(f"| {GRID_TITLES[g]} (N={N}, T={T}) | {a[:, 0].mean():.4f} | {a[:, 1].mean():.4f} | {fmt(rate(a[:, 2] >= .95))} |")
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------------------
# check: baseline mirror vs the real Study / Results.honest
# --------------------------------------------------------------------------------------
def check_against_library():
    import tempfile

    import honestsweep as hs
    n = 0
    for g in ("hold_pnl", "pos_smooth", "lag", "demo"):
        fn, axes = GRIDS[g]
        names = ["lookback", "hold" if g != "lag" else "lag"]
        for i in range(2):
            ss = np.random.SeedSequence([20260101, 1, NULL_T[g], i])
            data = make_data("null", NULL_T[g], ss)
            with tempfile.TemporaryDirectory() as d:
                study = hs.Study("chk", data=data, root=d)
                study.strategy(fn)
                h = study.run(dict(zip(names, axes)), n_jobs=1, progress=False).honest()
            ser, hold = make_series(g, data, ss)
            m = stats_for_sweep(ser, hold, clustering=False)
            assert abs(h.dsr_raw_n - m["dsr_base"]) < 1e-9, (g, i, h.dsr_raw_n, m["dsr_base"])
            assert abs(h.pbo - m["pbo"]) < 1e-9, (g, i, h.pbo, m["pbo"])
            assert h.n_trials_raw == m["N"] and abs(h.var_sharpe - m["var"]) < 1e-12, (g, i)
            assert h.verdict.endswith("survives deflation") == ((m["dsr_base"] >= .95) and not m["pbo"] > .5), (g, i)
            n += 1
    print(f"check OK: baseline mirror matches Study.run(...).honest() on {n} sweeps (DSR, PBO, V, N, verdict)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--power-reps", type=int, default=None, help="default: same as --reps")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--exp", nargs="*", default=["null", "slices", "mvn", "power"],
                    choices=["null", "slices", "mvn", "power"])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.check:
        check_against_library()
        return 0
    t0 = time.time()
    parts = []
    timing = {}
    if "null" in a.exp:
        t = time.time()
        df = exp_null(a.reps, a.workers, a.seed, ["hold_pnl", "pos_smooth", "lag", "demo", "indep_iid", "indep_ma"])
        timing["null"] = time.time() - t
        parts += ["## 1. False-positive rates on null data (Study-equivalent baseline)", "",
                  f"{a.reps} seeded null sweeps per grid; entries are percent (Monte Carlo s.e. in brackets).", "",
                  md_null(df), "## 2. What do the false-positive seeds have in common?", "", md_features(df),
                  "## 3. Candidate fixes on the same null sweeps", "", md_fixes(df)]
    if "slices" in a.exp:
        t = time.time()
        parts += ["## 4. Fixed-hold slices (hold_pnl grid, 10 lookbacks each, T=750)", "", exp_slices(a.reps, a.workers, a.seed)]
        timing["slices"] = time.time() - t
    if "mvn" in a.exp:
        t = time.time()
        parts += ["## 5. Correlated Gaussian trials, iid in time (N=60, T=750)", "",
                  exp_mvn(a.reps * 5, a.workers, a.seed), "Same, with the realised correlation matrix of each grid:", "",
                  exp_empirical_corr(a.reps * 2, a.seed)]
        timing["mvn"] = time.time() - t
    if "power" in a.exp:
        t = time.time()
        pr = a.power_reps or a.reps
        dfp = exp_power(pr, a.workers, a.seed, ["lag", "pos_smooth", "hold_pnl", "demo"])
        timing["power"] = time.time() - t
        parts += [f"## 6. Power: AR(1) phi={PHI} injected signal, T={POWER_T}, {pr} sweeps per cell", "", md_power(dfp)]
    foot = (f"Total wall time {(time.time() - t0) / 60:.1f} min on {a.workers} worker processes "
            f"(" + ", ".join(f"{k} {v / 60:.1f} min" for k, v in timing.items()) + f"); base seed {a.seed}; --reps {a.reps}.")
    out = "\n".join(parts) + "\n" + foot + "\n"
    print(out)
    path = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"correlated_grid_fp_reps{a.reps}.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(out)
    print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
