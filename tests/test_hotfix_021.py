"""Regression tests for the 0.2.1 hotfix: flat-series Sharpe in Study.run, fractional
periods_per_year in the CLI, and subprocesses importing the same honestsweep as the test run."""
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import honestsweep as hs
from honestsweep.ledger import Ledger

REPO = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "LOKY_MAX_CPU_COUNT": "2"}


def _data(n):
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.DataFrame({"ret": np.random.default_rng(0).normal(0, 0.01, n)}, index=idx)


@pytest.mark.parametrize("level", [0.1, 1e-9, -0.03])
@pytest.mark.parametrize("n", [3, 4, 7, 10, 50, 99, 252, 1000, 3000])
def test_flat_series_never_gets_huge_sharpe(tmp_path, n, level):
    def strat(data, a):
        if a == 3:
            return data["ret"] * 0 + level   # flat up to float round-off, std ~1e-17 not 0
        return data["ret"] * (1 + a) + a * 1e-4

    s = hs.Study("flat", data=_data(n), root=tmp_path / "flat")
    s.strategy(strat)
    r = s.run({"a": [1, 2, 3, 4, 5]}, n_jobs=1, progress=False)
    t = s.trials()
    flat = t[t.params.str.contains(": 3")]
    assert (flat.sharpe == 0.0).all()
    assert (flat.status == "failed").all()           # documented: zero volatility fails
    ok = t[t.status == "ok"]
    assert len(ok) == 4 and ok.sharpe.abs().max() < 10
    h = r.honest()
    assert math.isfinite(h.var_sharpe) and h.var_sharpe < 1
    assert math.isfinite(h.best_sharpe) and math.isfinite(h.dsr_raw_n)


def test_study_sharpe_matches_stats_sharpe(tmp_path):
    s = hs.Study("m", data=_data(300), root=tmp_path / "m")
    s.strategy(lambda data, a: data["ret"] * a + 1e-4)
    s.run({"a": [1, 2]}, n_jobs=1, progress=False)
    for _, row in s.trials().iterrows():
        a = json_a(row.params)
        assert row.sharpe == pytest.approx(hs.stats.sharpe(_data(300)["ret"] * a + 1e-4))


def json_a(params):
    import json
    return json.loads(params)["a"]


def _cli(args, home):
    return subprocess.run([sys.executable, "-m", "honestsweep.cli", *args], capture_output=True, text=True,
                          env={**ENV, "HONESTSWEEP_HOME": str(home)}, cwd=str(home.parent), timeout=120)


def test_cli_show_and_report_with_fractional_periods_per_year(tmp_path):
    home = tmp_path / "h"
    s = hs.Study("frac", data=_data(300), root=home / "frac")
    s.strategy(lambda data, a: data["ret"] * (1 + a) + a * 1e-4)
    s.run({"a": [1, 2, 3, 4]}, n_jobs=1, progress=False, periods_per_year=6.5)
    assert Ledger(home / "frac").get_meta("periods_per_year") in ("6.5", 6.5)
    p = _cli(["show", "frac"], home)
    assert p.returncode == 0, p.stderr
    p = _cli(["show", "frac", "--json"], home)
    assert p.returncode == 0, p.stderr
    p = _cli(["report", "frac", "-o", str(tmp_path / "r.html")], home)
    assert p.returncode == 0, p.stderr
    assert (tmp_path / "r.html").exists()


def test_subprocess_imports_the_same_honestsweep():
    """Guards the release gate: a child process must import the package this run imports,
    not a different checkout injected through PYTHONPATH or sys.path."""
    env = {k: v for k, v in ENV.items() if k != "PYTHONPATH"}
    out = subprocess.run([sys.executable, "-c", "import honestsweep; print(honestsweep.__file__)"],
                         capture_output=True, text=True, env=env, cwd=str(REPO.parent), timeout=60)
    assert out.returncode == 0, out.stderr
    assert Path(out.stdout.strip()).resolve() == Path(hs.__file__).resolve()
    for name in ("test_qa_report_cli.py", "test_qa_study.py", "test_readme_snippet.py"):
        text = (REPO / "tests" / name).read_text()
        assert '/ "src"' not in text, f"{name} must not put src/ on PYTHONPATH"
