"""Run the extra examples end to end (tiny grid, isolated ledger) as subprocesses."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("name", ["mean_reversion_demo", "breakout_demo"])
def test_example_runs(name, tmp_path):
    env = dict(os.environ, HONESTSWEEP_HOME=str(tmp_path / "home"), HONESTSWEEP_EXAMPLE_TRIALS="8")
    proc = subprocess.run([sys.executable, str(EXAMPLES / f"{name}.py")], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    assert "'params'" in proc.stdout
    assert "deflated Sharpe" in proc.stdout or "Sharpe" in proc.stdout
    assert list(tmp_path.glob("*_report.html"))
