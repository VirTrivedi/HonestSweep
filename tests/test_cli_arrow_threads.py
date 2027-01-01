"""The CLI limits Arrow's CPU thread pool (exit-time SIGABRT at old pins, docs/troubleshooting.md)."""
import os
import subprocess
import sys

import pyarrow as pa
import pytest

from honestsweep import cli as cli_mod
from tests.helpers.cli import cli, in_home
from tests.test_qa_report_cli import populate


def test_cli_sets_arrow_cpu_count_to_one(tmp_path):
    with in_home(tmp_path / "h"):
        pa.set_cpu_count(2)
        with pytest.raises(SystemExit):
            cli_mod.main(["--version"])
        assert pa.cpu_count() == 1


def test_helper_restores_cpu_count(tmp_path):
    pa.set_cpu_count(3)
    try:
        with in_home(tmp_path / "h"):
            pa.set_cpu_count(1)
        assert pa.cpu_count() == 3
    finally:
        pa.set_cpu_count(max(os.cpu_count() or 1, 1))


def test_in_process_cli_call_limits_threads(tmp_path):
    home = tmp_path / "h"
    populate(home)
    with in_home(home):
        pa.set_cpu_count(2)
        assert cli_mod.main(["ls"]) == 0
        assert pa.cpu_count() == 1


def test_failing_set_cpu_count_does_not_break_main(tmp_path, monkeypatch):
    def boom(n):
        raise RuntimeError("no")

    monkeypatch.setattr(pa, "set_cpu_count", boom)
    r = cli(["--version"], tmp_path / "h")
    assert r.returncode == 0 and "honestsweep" in r.stdout


def test_missing_pyarrow_does_not_break_main(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pyarrow", None)  # import raises ImportError
    assert cli(["--version"], tmp_path / "h").returncode == 0


@pytest.mark.skipif(sys.platform == "win32", reason="SIGABRT at exit was seen on Linux only")
def test_repeated_show_exits_cleanly_without_omp_limit(tmp_path):
    home = tmp_path / "h"
    populate(home)
    env = {k: v for k, v in os.environ.items() if k != "OMP_NUM_THREADS"}
    env["HONESTSWEEP_HOME"] = str(home)
    for i in range(30):
        p = subprocess.run([sys.executable, "-m", "honestsweep.cli", "show", "demo"], env=env, cwd=str(tmp_path),
                           capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, (i, p.returncode, p.stderr[-500:])
