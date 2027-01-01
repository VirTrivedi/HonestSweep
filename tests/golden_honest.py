"""Seeded sweeps whose Honest output is pinned in tests/fixtures/honest_golden.json.

The fixture was written from the pre-Evidence/Policy implementation (PR 5); test_evidence_golden
asserts the refactor reproduces every number. Regenerate only for a deliberate statistics change:
    python tests/golden_honest.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import honestsweep as hs

GRID = {"lookback": [2, 3, 5, 8, 10, 15, 20, 30, 40, 60], "lag": [1, 2, 3, 4, 5, 6]}
SMALL = {"lookback": [3, 10], "lag": [1, 2]}
TINY = {"lookback": [3, 10], "lag": [1]}


def lag_momentum(data, lookback, lag):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(lag)
    return (sig * r).iloc[lookback + lag:].dropna()


def noise(seed, n=500):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"ret": rng.normal(0, 0.01, n)}, index=pd.bdate_range("2018-01-01", periods=n))


def signal(seed, n=500, phi=0.3):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 0.01, n)
    r = np.empty(n)
    r[0] = e[0]
    for t in range(1, n):
        r[t] = phi * r[t - 1] + e[t]
    return pd.DataFrame({"ret": r}, index=pd.bdate_range("2018-01-01", periods=n))


# name -> (data builder, seed, grid, external trials, honest(S, seed))
SCENARIOS = {
    "noise_s0": (noise, 0, GRID, 0, (16, 0)),
    "noise_s1": (noise, 1, GRID, 0, (16, 0)),
    "noise_s2_external": (noise, 2, GRID, 25, (16, 0)),
    "signal_s0": (signal, 0, GRID, 0, (16, 0)),
    "signal_s3_strong": (lambda s: signal(s, phi=0.6), 3, GRID, 0, (8, 1)),
    "small_grid": (noise, 4, SMALL, 0, (16, 0)),
    "tiny_grid": (noise, 5, TINY, 0, (16, 0)),
    "short_series": (lambda s: noise(s, n=60), 6, SMALL, 0, (4, 2)),
}


def build(name: str, root: Path):
    make, seed, grid, n_ext, (S, hseed) = SCENARIOS[name]
    s = hs.Study(name, data=make(seed), root=root / name)
    s.strategy(lag_momentum)
    s.run(grid, n_jobs=1, progress=False)
    if n_ext:
        s.add_external_trials(n_ext, "golden")
    return s, S, hseed


def collect() -> dict:
    import numpy
    import sklearn
    out: dict = {"_meta": {"sklearn": sklearn.__version__, "numpy": numpy.__version__,
                           "pandas": pd.__version__,
                           "note": "effective-N fields depend on the scikit-learn clustering; "
                                   "compared strictly only on the same major.minor"}}
    with tempfile.TemporaryDirectory() as td:
        for name in SCENARIOS:
            s, S, hseed = build(name, Path(td))
            out[name] = s.results().honest(S=S, seed=hseed).to_dict()
            s.ledger.close()
    return out


if __name__ == "__main__":
    dest = Path(__file__).parent / "fixtures" / "honest_golden.json"
    dest.write_text(json.dumps(collect(), indent=1, sort_keys=True, default=float) + "\n")
    print("wrote", dest, file=sys.stderr)
