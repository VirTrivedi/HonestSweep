"""Time honestsweep on large ledgers. Not collected by pytest and not run in CI.

    python benchmarks/bench_large_ledger.py                 # 1k, 5k, 10k trials
    python benchmarks/bench_large_ledger.py --sizes 1000 2000 --skip-stats

Everything is built in a temporary directory that is deleted afterwards.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import shutil
import tempfile
import time

import numpy as np
import pandas as pd

import honestsweep as hs
from honestsweep.cli import main as cli_main

OBS = 60  # short return series per trial


def make_data(n: int = 100) -> pd.DataFrame:
    return pd.DataFrame({"ret": np.zeros(n)}, index=pd.bdate_range("2020-01-01", periods=n))


def trivial(data, seed):
    """Fast, distinct-per-seed random returns (not a real strategy)."""
    rng = np.random.default_rng(seed)
    return pd.Series(rng.normal(0.0005, 0.01, OBS), index=data.index[:OBS])


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return time.perf_counter() - t0, out


def quiet_cli(*argv):
    with contextlib.redirect_stdout(io.StringIO()):
        return cli_main(list(argv))


def bench(n: int, skip_stats: bool) -> dict:
    tmp = tempfile.mkdtemp(prefix="hs_bench_")
    os.environ["HONESTSWEEP_HOME"] = tmp
    try:
        data = make_data()
        study = hs.Study("bench", data=data)
        study.strategy(trivial)
        grid = {"seed": list(range(n))}
        row = {"n": n}
        row["first run"], res = timed(lambda: study.run(grid, n_jobs=1, progress=False))
        row["cached rerun"], _ = timed(lambda: study.run(grid, n_jobs=1, progress=False))
        row["Study.trials()"], t = timed(study.trials)
        assert len(t) == n
        if not skip_stats:
            row["honest()"], _ = timed(res.honest)
        row["cli ls"], _ = timed(lambda: quiet_cli("ls"))
        row["cli show"], _ = timed(lambda: quiet_cli("show", "bench"))
        out = os.path.join(tmp, "report.html")
        if not skip_stats:
            row["cli report"], _ = timed(lambda: quiet_cli("report", "bench", "-o", out))
        return row
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 10000])
    ap.add_argument("--skip-stats", action="store_true",
                    help="skip honest() and report (clustering is the slow part)")
    a = ap.parse_args()
    rows = [bench(n, a.skip_stats) for n in a.sizes]
    df = pd.DataFrame(rows).set_index("n").T
    print("\nSeconds per step\n" + df.round(3).to_string())
    if len(a.sizes) > 1:
        ratio = (df[a.sizes[-1]] / df[a.sizes[0]]).round(1)
        print(f"\nRatio {a.sizes[-1]} / {a.sizes[0]} (linear = {a.sizes[-1] / a.sizes[0]:.0f}x)")
        print(ratio.to_string())


if __name__ == "__main__":
    main()
