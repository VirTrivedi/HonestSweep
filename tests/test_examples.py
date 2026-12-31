"""Run the example scripts end to end with a tiny trial count."""
import importlib.util
from pathlib import Path

import pytest

from tests.helpers.subprocess import run_py

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _run(script, tmp_path, trials="6"):
    return run_py(EXAMPLES / script, cwd=tmp_path, timeout=300,
                  HONESTSWEEP_HOME=tmp_path / "home", HONESTSWEEP_EXAMPLE_TRIALS=trials)


def test_examples_exist_and_are_guarded():
    for name in ("null_demo.py", "optuna_demo.py", "ray_demo.py"):
        assert '__name__ == "__main__"' in (EXAMPLES / name).read_text()


@pytest.mark.skipif(importlib.util.find_spec("optuna") is None, reason="optuna not installed")
def test_optuna_demo_runs(tmp_path):
    p = _run("optuna_demo.py", tmp_path)
    assert p.returncode == 0, p.stderr
    assert "after 6 trials" in p.stdout


@pytest.mark.ray
@pytest.mark.skipif(importlib.util.find_spec("ray") is None, reason="ray not installed")
def test_ray_demo_runs(tmp_path):
    p = _run("ray_demo.py", tmp_path, trials="4")
    assert p.returncode == 0, p.stderr
    assert "after 4 trials" in p.stdout
