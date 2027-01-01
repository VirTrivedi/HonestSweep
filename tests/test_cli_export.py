"""CLI: `export` and `show --json`."""
from __future__ import annotations

import csv
import io
import json
import os
import subprocess
import sys

import pytest

from honestsweep.cli import main
from honestsweep.store import Ledger
from tests.helpers.cli import cli
from tests.test_qa_report_cli import populate


def _row(i, params, status="ok", **kw):
    r = {"study": "s", "params": json.dumps(params, sort_keys=True, ensure_ascii=False),
         "code_hash": "c", "data_hash": "d", "cache_key": f"k{i}", "status": status, "error": None,
         "n_obs": 10, "sharpe": 0.1 * i, "run_id": 1, "grid_pos": i}
    r.update(kw)
    return r


def _study(home, name, rows):
    led = Ledger(home / name)
    for r in rows:
        led.add(r)
    led.close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "h"
    monkeypatch.setenv("HONESTSWEEP_HOME", str(h))
    return h


def run_cli(capsys, *args):
    code = main(list(args))
    cap = capsys.readouterr()
    return code, cap.out, cap.err


def test_export_empty_study(home, capsys):
    _study(home, "empty", [])
    code, out, _ = run_cli(capsys, "export", "empty", "--format", "csv")
    assert code == 0
    rows = list(csv.reader(io.StringIO(out)))
    assert len(rows) == 1 and "trial_id" in rows[0] and "params" in rows[0]
    code, out, _ = run_cli(capsys, "export", "empty", "--format", "json")
    assert code == 0 and json.loads(out) == []


def test_export_includes_failed_trials(home, capsys):
    _study(home, "f", [_row(1, {"a": 1}), _row(2, {"a": 2}, status="failed", error="boom", sharpe=None,
                                               n_obs=None)])
    _, out, _ = run_cli(capsys, "export", "f", "--format", "json")
    data = json.loads(out)
    assert [d["status"] for d in data] == ["ok", "failed"]
    assert data[1]["error"] == "boom" and data[1]["sharpe"] is None
    assert data[0]["params"] == {"a": 1}  # params emitted as JSON, not a string
    _, out, _ = run_cli(capsys, "export", "f", "--format", "csv")
    rows = list(csv.DictReader(io.StringIO(out)))
    assert [r["status"] for r in rows] == ["ok", "failed"]
    assert rows[1]["sharpe"] == "" and rows[1]["error"] == "boom"
    assert json.loads(rows[0]["params"]) == {"a": 1}


def test_export_default_format_is_csv(home, capsys):
    _study(home, "d", [_row(1, {"a": 1})])
    _, out, _ = run_cli(capsys, "export", "d")
    assert out.startswith("trial_id,")


def test_export_unknown_study(home, capsys):
    code, out, err = run_cli(capsys, "export", "nope")
    assert code == 1 and out == "" and "no study" in err and "Traceback" not in err
    assert not (home / "nope").exists()


@pytest.mark.parametrize("name", ["..", "../x", "a/b", ""])
def test_export_invalid_name(home, capsys, name):
    code, out, err = run_cli(capsys, "export", name)
    assert code == 2 and out == "" and "invalid study name" in err


def test_export_non_ascii_params(home, capsys, tmp_path):
    p = {"名前": "café ☕", "k": [1, 2]}
    _study(home, "u", [_row(1, p)])
    _, out, _ = run_cli(capsys, "export", "u", "--format", "json")
    assert json.loads(out)[0]["params"] == p
    assert "café ☕" in out  # not \u-escaped
    dest = tmp_path / "o.csv"
    run_cli(capsys, "export", "u", "--out", str(dest))
    rows = list(csv.DictReader(io.StringIO(dest.read_bytes().decode("utf-8"))))
    assert json.loads(rows[0]["params"]) == p


def test_export_out_creates_new_dir(home, capsys, tmp_path):
    _study(home, "o", [_row(1, {"a": 1})])
    dest = tmp_path / "new" / "deeper" / "o.json"
    code, out, err = run_cli(capsys, "export", "o", "--format", "json", "--out", str(dest))
    assert code == 0 and out == ""  # nothing on stdout when writing a file
    assert len(json.loads(dest.read_text("utf-8"))) == 1
    assert "1 ledger rows" in err


def test_export_stdout_piping(tmp_path):
    home = tmp_path / "h"
    _study(home, "p", [_row(1, {"a": "é"}), _row(2, {"a": 2})])
    pr = cli(["export", "p", "--format", "json"], home)
    assert pr.returncode == 0 and pr.stderr == ""
    assert len(json.loads(pr.stdout)) == 2  # stdout is only the payload
    # inherit the full environment (Windows needs SYSTEMROOT etc. to initialise winsock)
    env = {**os.environ, "HONESTSWEEP_HOME": str(home), "PYTHONIOENCODING": "ascii"}
    raw = subprocess.run([sys.executable, "-m", "honestsweep.cli", "export", "p", "--format", "json"],
                         capture_output=True, env=env, timeout=120)
    assert raw.returncode == 0 and "é".encode() in raw.stdout  # UTF-8 regardless of stdout encoding


def test_show_json_and_export_real_study(tmp_path):
    home = tmp_path / "h"
    assert populate(home).returncode == 0
    sh = cli(["show", "demo", "--json"], home)
    assert sh.returncode == 0, sh.stderr[-500:]
    d = json.loads(sh.stdout)
    assert d["n_trials_raw"] == 4 and "dsr_raw_n" in d and isinstance(d["flags"], list)
    assert isinstance(d["best_params"], dict)
    plain = cli(["show", "demo"], home)
    assert "4 distinct trials" in plain.stdout and not plain.stdout.lstrip().startswith("{")
    ex = json.loads(cli(["export", "demo", "--format", "json"], home).stdout)
    assert len(ex) == 4 and all(isinstance(r["params"], dict) for r in ex)


def test_show_json_no_ok_trials_and_unknown(home, capsys):
    _study(home, "bad", [_row(1, {"a": 1}, status="failed", error="x")])
    code, out, err = run_cli(capsys, "show", "bad", "--json")
    assert code == 1 and out == "" and "no successful trials" in err
    code, out, err = run_cli(capsys, "show", "nope", "--json")
    assert code == 1 and out == "" and "no study" in err


def test_version_flag(capsys):
    import honestsweep
    with pytest.raises(SystemExit) as e:
        main(["--version"])
    assert e.value.code == 0
    assert capsys.readouterr().out == f"honestsweep {honestsweep.__version__}\n"


def test_version_flag_subprocess():
    import honestsweep
    r = subprocess.run([sys.executable, "-m", "honestsweep.cli", "--version"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0
    assert r.stdout.strip() == f"honestsweep {honestsweep.__version__}"


def _cli_env(home):
    from tests.test_qa_report_cli import ENV
    return {**ENV, "HONESTSWEEP_HOME": str(home)}


@pytest.mark.parametrize("fmt", ["csv", "json"])
def test_export_closed_pipe_is_quiet(home, fmt):
    _study(home, "big", [_row(i, {"a": i, "pad": "x" * 200}) for i in range(1, 1000)])  # >> pipe buffer
    p = subprocess.Popen([sys.executable, "-m", "honestsweep.cli", "export", "big", "--format", fmt],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=_cli_env(home))
    assert len(p.stdout.read(100)) == 100
    p.stdout.close()  # like `| head -c 100`
    err = p.stderr.read().decode()
    assert p.wait(timeout=60) == 0
    assert "BrokenPipe" not in err and "Traceback" not in err, err


def test_ls_empty_hint_and_subcommand_help(home, capsys):
    code, out, err = run_cli(capsys, "ls")
    assert code == 0 and out == "" and "no studies under" in err
    with pytest.raises(SystemExit):
        main(["--help"])
    helptext = capsys.readouterr().out
    for cmd in ("ls", "show", "report", "export", "verify"):
        line = next(ln for ln in helptext.splitlines() if ln.strip().startswith(cmd + " "))
        assert len(line.split()) > 1, f"{cmd} has no help string"
