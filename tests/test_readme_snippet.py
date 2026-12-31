"""The README quickstart must run verbatim from a fresh directory."""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_readme_quickstart_runs(tmp_path):
    readme = (ROOT / "README.md").read_text()
    code = re.search(r"```python\n(.*?)```", readme, re.DOTALL).group(1)
    (tmp_path / "quickstart.py").write_text(code)
    env = {**os.environ, "HONESTSWEEP_HOME": str(tmp_path / "home"), "LOKY_MAX_CPU_COUNT": "2",
           "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)])}
    p = subprocess.run([sys.executable, "quickstart.py"], cwd=tmp_path, env=env,
                       capture_output=True, text=True, timeout=180)
    assert p.returncode == 0, p.stderr
    assert "sharpe_annualized" in p.stdout and "deflated Sharpe" in p.stdout
    assert (tmp_path / "report.html").exists()
