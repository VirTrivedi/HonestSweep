"""Run the extra examples end to end (tiny grid, isolated ledger) as subprocesses."""
from pathlib import Path

import pytest

from tests.helpers.subprocess import run_py

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("name", ["mean_reversion_demo", "breakout_demo"])
def test_example_runs(name, tmp_path):
    proc = run_py(EXAMPLES / f"{name}.py", cwd=tmp_path, timeout=300,
                  HONESTSWEEP_HOME=tmp_path / "home", HONESTSWEEP_EXAMPLE_TRIALS="8")
    assert proc.returncode == 0, proc.stderr
    assert "'params'" in proc.stdout
    assert "deflated Sharpe" in proc.stdout or "Sharpe" in proc.stdout
    assert list(tmp_path.glob("*_report.html"))
