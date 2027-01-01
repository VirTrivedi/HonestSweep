"""End-to-end CLI smoke tests in a real interpreter (entry point, exit codes, output files).

Everything else about the CLI is tested in-process through ``tests.helpers.cli``; these few keep
``python -m honestsweep.cli`` itself covered. The sweep that feeds them runs in-process.
"""
import os

import pytest

from tests.cli_diag import run_cli
from tests.test_qa_report_cli import populate


@pytest.fixture
def home(tmp_path):
    return tmp_path / "h"


def _proc(args, home):
    return run_cli(args, {**os.environ, "HONESTSWEEP_HOME": str(home)}, cwd=str(home.parent))


def test_process_ls_show_report(home):
    populate(home)
    assert _proc(["ls"], home).stdout.strip() == "demo\t4 distinct trials, 4 ledger rows"
    sh = _proc(["show", "demo"], home)
    assert sh.returncode == 0 and "4 distinct trials" in sh.stdout
    out = home.parent / "p.html"
    rp = _proc(["report", "demo", "-o", str(out)], home)
    assert rp.returncode == 0, rp.stderr[-800:]
    assert out.exists() and "<html" in out.read_text(encoding="utf-8").lower()


@pytest.mark.parametrize("args", [[], ["zap"]])
def test_process_bad_args_exit_2(home, args):
    assert _proc(args, home).returncode == 2


def test_process_unknown_study_exit_1(home):
    p = _proc(["show", "nope"], home)
    assert p.returncode == 1 and "no study" in p.stderr
