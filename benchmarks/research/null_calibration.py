"""Monte Carlo calibration of honestsweep's verdict on pure-noise sweeps.

Not collected by pytest. Run from the repo root:

    python benchmarks/research/null_calibration.py --reps 300 --workers 3
    python benchmarks/research/null_calibration.py --reps 20 --quick          # smoke test

Every simulated sweep is pure i.i.d. Gaussian noise (zero true Sharpe for every trial), so any
"positive" outcome is a false positive. The statistics are computed with the same stats
functions, in the same way, as ``Results.honest`` (src/honestsweep/results.py); the module
``replicate_honest`` below mirrors that method line by line. ``--check`` verifies the mirror
against the real ``Study`` / ``Results.honest`` API on a few small sweeps.

Outcomes measured per cell (shape x N x T), over ``--reps`` sweeps:

* verdict_pos   : verdict ends in "survives deflation" (dsr_raw >= 0.95 and not pbo > 0.5)
* dsr_raw>.95   : P(DSR at raw N > 0.95)
* dsr_eff>.95   : P(DSR at N_eff (ONC-style clustering) > 0.95)
* dsr_simple>.95: P(DSR at the simple rho-bar N_eff, with the all-trials Sharpe variance)
* pbo>.5        : P(PBO > 0.5), the second "likely overfit" flag
* eff_verdict   : hypothetical verdict using DSR at N_eff instead of raw N (NOT what the library does)
* psr>.95       : PSR(0) of the best trial, no deflation at all (baseline)
* N_eff median [5%, 95%] versus the true cluster count where known
* oracle>.95    : (block shapes only) DSR at the TRUE cluster count, with the variance of the
                  true cluster representatives; separates "wrong concept" from "clustering error"
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

# keep numeric libraries single-threaded; we parallelise across cells instead
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from honestsweep import stats as st

SHAPES = ["independent", "smooth_grid", "strategy_grid", "block5", "block_n10"]
NS = [20, 100, 250]
TS = [250, 1000, 2500]
GRID_DIMS = {20: (2, 2, 5), 100: (5, 5, 4), 250: (5, 10, 5)}   # lookback x entry x exit
SMOOTH_SIGMA = 1.0     # gaussian kernel width, in grid steps, for smooth_grid
BLOCK_RHO = 0.9        # within-block correlation


# --------------------------------------------------------------------------------------
# simulators: each returns (T x N array of returns, true_cluster_count or None, labels or None)
# --------------------------------------------------------------------------------------
def sim_independent(rng, N, T):
    return rng.standard_normal((T, N)) * 0.01, N, np.arange(N)


def sim_smooth_grid(rng, N, T):
    """Latent noise on a 3-D parameter grid, smoothed across neighbouring parameter values, so
    neighbouring configurations are strongly correlated and correlation decays with distance."""
    dims = GRID_DIMS[N]
    cube = rng.standard_normal((T, *dims))
    cube = gaussian_filter(cube, sigma=(0, *[SMOOTH_SIGMA if d > 1 else 0 for d in dims]), mode="nearest")
    x = cube.reshape(T, -1)
    x = x / x.std(axis=0, ddof=1) * 0.01
    return x, None, None


def sim_strategy_grid(rng, N, T):
    """A real (noise-driven) mean-reversion rule on a random-walk price: lookback x entry z x
    position smoothing ("exit" proxy). Parameter ranges overlap, so trades overlap. Returns are
    near zero-mean because the price has no mean reversion to find."""
    L, E, X = GRID_DIMS[N]
    lookbacks = np.unique(np.round(np.geomspace(5, 120, L)).astype(int))
    while len(lookbacks) < L:
        lookbacks = np.unique(np.append(lookbacks, lookbacks.max() + 7))
    entries = np.linspace(0.25, 2.0, E)
    spans = np.geomspace(1.5, 15, X)
    ret = rng.standard_normal(T + 130) * 0.01
    price = pd.Series(np.exp(np.cumsum(ret)))
    cols = []
    for lb in lookbacks[:L]:
        z = ((price - price.rolling(lb).mean()) / price.rolling(lb).std()).to_numpy()
        for e in entries:
            raw = np.where(np.abs(z) > e, -np.sign(z), 0.0)
            raw = np.nan_to_num(raw)
            pos_df = pd.DataFrame({j: raw for j in range(len(spans))})
            for j, sp in enumerate(spans):
                pos_df[j] = pd.Series(raw).ewm(span=sp, adjust=False).mean()
            pnl = pos_df.shift(1).to_numpy() * ret[:, None]
            cols.append(pnl[-T:])
    x = np.column_stack(cols)
    # a degenerate column (never trades) has zero variance; the library handles constants, but
    # keep the sweep meaningful by adding a negligible jitter-free guard: leave as is.
    return x, None, None


def sim_block(rng, N, T, K):
    """K independent blocks; within-block correlation BLOCK_RHO (one-factor model)."""
    labels = np.arange(N) % K
    f = rng.standard_normal((T, K))
    e = rng.standard_normal((T, N))
    x = np.sqrt(BLOCK_RHO) * f[:, labels] + np.sqrt(1 - BLOCK_RHO) * e
    return x * 0.01, K, labels


def simulate(shape, rng, N, T):
    if shape == "independent":
        return sim_independent(rng, N, T)
    if shape == "smooth_grid":
        return sim_smooth_grid(rng, N, T)
    if shape == "strategy_grid":
        return sim_strategy_grid(rng, N, T)
    if shape == "block5":
        return sim_block(rng, N, T, 5)
    if shape == "block_n10":
        return sim_block(rng, N, T, max(2, N // 10))
    raise ValueError(shape)


# --------------------------------------------------------------------------------------
# the statistics, mirroring Results.honest
# --------------------------------------------------------------------------------------
def replicate_honest(mat: np.ndarray, S: int = 16, seed: int = 0, labels_true=None) -> dict:
    """Mirror of Results.honest on a T x N matrix of N ok trials (n_raw == N, no failed trials)."""
    T, N = mat.shape
    sharpes = np.array([st.sharpe(mat[:, j]) for j in range(N)])
    ib = int(np.argmax(sharpes))          # idxmax -> first max
    sr = float(sharpes[ib])
    skew, kurt = st.moments(mat[:, ib])
    var_all = float(np.var(sharpes, ddof=1)) if N > 1 else 0.0
    df = pd.DataFrame(mat)
    n_eff = n_eff_simple = pbo = None
    var_eff = var_all
    if N >= 3 and T >= 10:
        k, labels, _ = st.effective_n_clustering(df, seed=seed)
        n_eff = float(k)
        reps = st.cluster_representatives(df, labels)
        rs = np.array([st.sharpe(reps[c]) for c in reps.columns])
        if len(rs) > 1:
            var_eff = float(np.var(rs, ddof=1))
        n_eff_simple = float(st.effective_n_fallback(df))
    if N >= 2 and T >= 4:
        pbo = float(st.cscv(df, S=S, seed=seed).pbo)
    dsr_raw = st.dsr(sr, T, skew, kurt, N, var_all)
    dsr_eff = st.dsr(sr, T, skew, kurt, n_eff, var_eff) if n_eff else None
    dsr_simple = st.dsr(sr, T, skew, kurt, n_eff_simple, var_all) if n_eff_simple else None
    out = {
        "psr": st.psr(sr, T, skew, kurt, 0.0), "dsr_raw": dsr_raw, "dsr_eff": dsr_eff,
        "dsr_simple": dsr_simple, "n_eff": n_eff, "n_eff_simple": n_eff_simple, "pbo": pbo,
        "sr_best_ann": sr * np.sqrt(252), "var_all": var_all,
    }
    # exact verdict logic of results.py
    out["verdict_pos"] = not (dsr_raw < 0.95 or (pbo or 0) > 0.5)
    out["eff_verdict_pos"] = (dsr_eff is not None) and not (dsr_eff < 0.95 or (pbo or 0) > 0.5)
    if labels_true is not None:
        reps_t = st.cluster_representatives(df, labels_true)
        rs_t = np.array([st.sharpe(reps_t[c]) for c in reps_t.columns])
        kt = len(rs_t)
        out["oracle_dsr"] = st.dsr(sr, T, skew, kurt, kt, float(np.var(rs_t, ddof=1)) if kt > 1 else 0.0)
    return out


# --------------------------------------------------------------------------------------
# cell runner
# --------------------------------------------------------------------------------------
def _cell_seed(base, shape, N, T):
    # stable across processes (no str hash randomisation)
    s = sum((i + 1) * ord(c) for i, c in enumerate(shape))
    return np.random.SeedSequence([base, s, N, T])


def run_cell(args):
    shape, N, T, reps, base_seed = args
    rng = np.random.default_rng(_cell_seed(base_seed, shape, N, T))
    t0 = time.time()
    rows, true_k = [], None
    for _ in range(reps):
        mat, true_k, labels = simulate(shape, rng, N, T)
        rows.append(replicate_honest(mat, labels_true=labels if shape.startswith("block") else None))
    df = pd.DataFrame(rows)
    return {"shape": shape, "N": N, "T": T, "reps": reps, "true_k": true_k, "df": df, "secs": time.time() - t0}


def _rate(x):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    p = float(x.mean()) if x.size else float("nan")
    return p, float(np.sqrt(p * (1 - p) / max(x.size, 1)))


def summarize(res) -> dict:
    df = res["df"]
    def r(col, thr=0.95):
        return _rate((df[col].astype(float) > thr).where(df[col].notna()))
    out = {"shape": res["shape"], "N": res["N"], "T": res["T"], "reps": res["reps"], "true_k": res["true_k"],
               "secs": res["secs"]}
    out["verdict_pos"] = _rate(df["verdict_pos"].astype(float))
    out["dsr_raw"] = r("dsr_raw")
    out["dsr_eff"] = r("dsr_eff")
    out["dsr_simple"] = r("dsr_simple")
    out["pbo"] = r("pbo", 0.5)
    out["eff_verdict"] = _rate(df["eff_verdict_pos"].astype(float))
    out["psr"] = r("psr")
    ne = df["n_eff"].astype(float)
    out["n_eff_q"] = (float(ne.quantile(0.5)), float(ne.quantile(0.05)), float(ne.quantile(0.95)))
    out["oracle"] = r("oracle_dsr") if "oracle_dsr" in df else None
    out["median_dsr_raw"] = float(df["dsr_raw"].median())
    out["median_dsr_eff"] = float(df["dsr_eff"].median())
    return out


def fmt_rate(pr):
    if pr is None:
        return "-"
    p, se = pr
    return f"{100 * p:.1f} ({100 * se:.1f})"


def render(summaries, reps):
    L = []
    L.append(f"Reps per cell: {reps}. Entries are percent of null sweeps (Monte Carlo s.e. in brackets). "
             "Nominal target for every false-positive column is 5.")
    L.append("")
    L.append("| shape | N | T | true K | N_eff med [5,95] | verdict pos | DSR raw>.95 | DSR N_eff>.95 "
             "| DSR simple>.95 | PBO>.5 | hypothetical N_eff verdict | PSR>.95 (no deflation) | oracle DSR(K)>.95 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summaries:
        m, lo, hi = s["n_eff_q"]
        L.append(
            f"| {s['shape']} | {s['N']} | {s['T']} | {s['true_k'] if s['true_k'] is not None else 'n/a'} "
            f"| {m:.0f} [{lo:.0f}, {hi:.0f}] | {fmt_rate(s['verdict_pos'])} | {fmt_rate(s['dsr_raw'])} "
            f"| {fmt_rate(s['dsr_eff'])} | {fmt_rate(s['dsr_simple'])} | {fmt_rate(s['pbo'])} "
            f"| {fmt_rate(s['eff_verdict'])} | {fmt_rate(s['psr'])} | {fmt_rate(s['oracle'])} |")
    return "\n".join(L)


# --------------------------------------------------------------------------------------
def check_against_library():
    """Compare replicate_honest with the real Study/Results.honest on small sweeps."""
    import tempfile

    import honestsweep as hs

    rng = np.random.default_rng(123)
    n_ok = 0
    for shape, N, T in [("independent", 12, 300), ("block5", 20, 400), ("smooth_grid", 20, 300)]:
        mat, _, _ = simulate(shape, rng, N, T)
        idx = pd.date_range("2000-01-01", periods=T, freq="B")
        cols = {f"c{j}": pd.Series(mat[:, j], index=idx) for j in range(N)}
        with tempfile.TemporaryDirectory() as d:
            study = hs.Study("chk", data=pd.DataFrame({"x": np.zeros(T)}, index=idx), root=d)

            @study.strategy
            def fn(data, c, cols=cols):
                return cols[c]

            res = study.run({"c": list(cols)}, n_jobs=1, progress=False)
            h = res.honest()
        mine = replicate_honest(mat)
        pairs = [("dsr_raw_n", "dsr_raw"), ("dsr_effective_n", "dsr_eff"), ("pbo", "pbo"),
                 ("n_trials_effective", "n_eff"), ("psr", "psr")]
        for lib_k, my_k in pairs:
            a, b = getattr(h, lib_k), mine[my_k]
            assert abs(a - b) < 1e-9, (shape, lib_k, a, b)
        assert h.verdict.endswith("survives deflation") == mine["verdict_pos"], (shape, h.verdict)
        n_ok += 1
    print(f"check OK: replicate_honest matches Results.honest on {n_ok} sweeps")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reps", type=int, default=300, help="null sweeps per cell")
    ap.add_argument("--seed", type=int, default=20260101)
    ap.add_argument("--workers", type=int, default=3, help="processes (library itself runs n_jobs=1)")
    ap.add_argument("--shapes", nargs="*", default=SHAPES, choices=SHAPES)
    ap.add_argument("--n", nargs="*", type=int, default=NS)
    ap.add_argument("--t", nargs="*", type=int, default=TS)
    ap.add_argument("--quick", action="store_true", help="only N=20,100 and T=250,1000")
    ap.add_argument("--check", action="store_true", help="verify the mirror against the real Study API and exit")
    ap.add_argument("--out", default=None, help="markdown output path")
    a = ap.parse_args(argv)
    if a.check:
        check_against_library()
        return 0
    ns, ts = (a.n, a.t)
    if a.quick:
        ns, ts = [n for n in ns if n <= 100], [t for t in ts if t <= 1000]
    cells = [(s, n, t, a.reps, a.seed) for s in a.shapes for n in ns for t in ts]
    t0 = time.time()
    summaries = []
    with ProcessPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for res in ex.map(run_cell, cells):
            s = summarize(res)
            summaries.append(s)
            print(f"  done {s['shape']} N={s['N']} T={s['T']} in {s['secs']:.0f}s", file=sys.stderr, flush=True)
    total = time.time() - t0
    table = render(summaries, a.reps)
    footer = f"\nTotal wall time {total / 60:.1f} min on {a.workers} worker process(es); seed {a.seed}."
    out = table + footer
    print(out)
    path = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), "results",
                                 f"null_calibration_reps{a.reps}.md")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(out + "\n")
    print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
