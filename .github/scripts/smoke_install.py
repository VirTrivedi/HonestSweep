"""Post-publish smoke test: run a tiny study against the installed honestsweep.

Usage: python smoke_install.py EXPECTED_VERSION
"""
import sys
import tempfile

import numpy as np
import pandas as pd

import honestsweep as hs


def momentum(data, lookback):
    r = data["ret"]
    sig = np.sign(r.rolling(lookback).sum()).shift(1)
    return (sig * r).dropna()


def main() -> None:
    expected = sys.argv[1]
    assert hs.__version__ == expected, f"installed {hs.__version__}, expected {expected}"
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=300)
    data = pd.DataFrame({"ret": rng.normal(0, 0.01, 300)}, index=idx)
    with tempfile.TemporaryDirectory() as tmp:
        study = hs.Study("smoke", data=data, root=tmp)
        study.strategy(momentum)
        res = study.run({"lookback": [5, 10, 20]}, n_jobs=1)
        print(res.best())
        print(res.honest())
    print("smoke ok", hs.__version__)


if __name__ == "__main__":
    main()
