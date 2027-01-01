import os
import signal
import sys

import pytest

from tests.cli_diag import run_cli


def test_run_cli_normal(tmp_path):
    r = run_cli(["--help"], dict(os.environ, HONESTSWEEP_HOME=str(tmp_path)))
    assert r.returncode == 0 and "show" in r.stdout


@pytest.mark.skipif(not hasattr(signal, "SIGUSR1"), reason="POSIX only")
def test_run_cli_hang_reports_thread_dump(tmp_path):
    boot = ("import faulthandler, signal, time\n"
            "faulthandler.register(signal.SIGUSR1, all_threads=True)\n"
            "def stuck_here(): time.sleep(60)\n"
            "stuck_here()\n")
    with pytest.raises(AssertionError) as e:
        run_cli([], dict(os.environ, HONESTSWEEP_HOME=str(tmp_path)), timeout=3, _boot=boot)
    assert "hung" in str(e.value) and "stuck_here" in str(e.value)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX abort")
def test_run_cli_abort_dumps_stack(tmp_path):
    boot = "import os\ndef boom(): os.abort()\nboom()\n"
    r = run_cli([], dict(os.environ, HONESTSWEEP_HOME=str(tmp_path)), timeout=30, _boot=boot)
    assert r.returncode != 0 and "boom" in r.stderr
